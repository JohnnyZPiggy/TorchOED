# P15 / L10 — Adaptive λ (Normal Insertion) vs Uniform Λ for §271(c) Integer Front Tolerance (#2502)

## Question & Decision
- **Decision:** **NO-GO** on the 77 open instances of F2/F4 (`adaptive(11) / uniform(11)` median `delta` = `1.000297` > `0.75`; `adaptive(11)` median `delta` = `0.075332` vs `uniform(11)` `0.075310`; median `delta_true` = `0.021274` vs `0.021274`).
- **Smallest adaptive `Q` with median `delta <= uniform(17)` (`0.075314`):** `none`.
- **Git SHA (`probe.py`):** `6eae3e5c37f56a5639bd3c668ad551355228eba7` · **Seeds:** F2 `7100..7149`, F4 `7200..7249`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `478.1948 s`, summed CPU: `3819.3281 s`.

## Overall Medians on the 77 Open Instances
| Scheme | Q | Median `delta` | Median `delta_true` | Median `delta - delta_true` |
|---|---:|---:|---:|---:|
| uniform | 5 | 0.075556 | 0.021274 | 0.047760 |
| uniform | 7 | 0.075520 | 0.021274 | 0.048426 |
| uniform | 11 | 0.075310 | 0.021274 | 0.048261 |
| uniform | 17 | 0.075314 | 0.020845 | 0.048055 |
| adaptive | 5 | 0.076312 | 0.022978 | 0.047760 |
| adaptive | 7 | 0.075362 | 0.021274 | 0.049158 |
| adaptive | 11 | 0.075332 | 0.021274 | 0.048052 |
| adaptive | 17 | 0.075332 | 0.020845 | 0.048052 |

## Per-(Family, n) Medians on the Open Instances
| Family | Open | Scheme | Q | Median `delta` | Median `delta_true` | Median `delta - delta_true` |
|---|---:|---|---:|---:|---:|---:|
| F2_n4 | 12 | uniform | 5 | 0.129861 | 0.044494 | 0.061547 |
| F2_n4 | 12 | uniform | 7 | 0.130312 | 0.044494 | 0.061547 |
| F2_n4 | 12 | uniform | 11 | 0.129796 | 0.037150 | 0.062355 |
| F2_n4 | 12 | uniform | 17 | 0.129515 | 0.037150 | 0.062050 |
| F2_n4 | 12 | adaptive | 5 | 0.135144 | 0.044494 | 0.062513 |
| F2_n4 | 12 | adaptive | 7 | 0.129661 | 0.037150 | 0.061944 |
| F2_n4 | 12 | adaptive | 11 | 0.129661 | 0.037150 | 0.061944 |
| F2_n4 | 12 | adaptive | 17 | 0.129552 | 0.037150 | 0.061944 |
| F2_n6 | 23 | uniform | 5 | 0.068482 | 0.022978 | 0.043954 |
| F2_n6 | 23 | uniform | 7 | 0.068482 | 0.022978 | 0.046095 |
| F2_n6 | 23 | uniform | 11 | 0.068482 | 0.022978 | 0.043069 |
| F2_n6 | 23 | uniform | 17 | 0.068482 | 0.022978 | 0.045153 |
| F2_n6 | 23 | adaptive | 5 | 0.069438 | 0.022978 | 0.045321 |
| F2_n6 | 23 | adaptive | 7 | 0.069143 | 0.022978 | 0.043954 |
| F2_n6 | 23 | adaptive | 11 | 0.068482 | 0.022978 | 0.045321 |
| F2_n6 | 23 | adaptive | 17 | 0.068482 | 0.022978 | 0.045321 |
| F4_n5 | 21 | uniform | 5 | 0.079149 | 0.023391 | 0.052294 |
| F4_n5 | 21 | uniform | 7 | 0.078475 | 0.023391 | 0.051972 |
| F4_n5 | 21 | uniform | 11 | 0.077109 | 0.023391 | 0.051972 |
| F4_n5 | 21 | uniform | 17 | 0.077229 | 0.021274 | 0.052783 |
| F4_n5 | 21 | adaptive | 5 | 0.079343 | 0.026111 | 0.052294 |
| F4_n5 | 21 | adaptive | 7 | 0.078475 | 0.023391 | 0.052294 |
| F4_n5 | 21 | adaptive | 11 | 0.077173 | 0.023391 | 0.051972 |
| F4_n5 | 21 | adaptive | 17 | 0.077173 | 0.021274 | 0.052783 |
| F4_n7 | 21 | uniform | 5 | 0.058664 | 0.016563 | 0.035330 |
| F4_n7 | 21 | uniform | 7 | 0.058664 | 0.016563 | 0.035330 |
| F4_n7 | 21 | uniform | 11 | 0.058315 | 0.016563 | 0.034854 |
| F4_n7 | 21 | uniform | 17 | 0.058246 | 0.016563 | 0.034730 |
| F4_n7 | 21 | adaptive | 5 | 0.058664 | 0.016790 | 0.033723 |
| F4_n7 | 21 | adaptive | 7 | 0.058664 | 0.016563 | 0.035182 |
| F4_n7 | 21 | adaptive | 11 | 0.058505 | 0.016563 | 0.034728 |
| F4_n7 | 21 | adaptive | 17 | 0.058246 | 0.016563 | 0.034728 |

## Oracles
- **O1 (validity, `delta(Q) >= delta_true(Q) - 1e-12` across all 200 instances, both schemes, all Q):** PASS (`0` violations, `min_slack = 2.281804e-03`).
- **O2 (uniform(11) reproduces `reports/p15-l10-integer-headroom/results.json` on this host):** PASS (`open_match = True`, `max_err = 0.000e+00 <= 1e-12`).
- **O3 (cell loop `max_j c_j` matches `integer_front_bound` delta before clamping at every adaptive step):** PASS (`max_err = 0.000e+00 <= 1e-12`).

## Next Question
Because adaptive weight selection leaves both `delta` and `delta_true` essentially unchanged across `Q in {5, 7, 11, 17}`, the remaining looseness is attributed to rounding (`delta_true` stays at the rounded points whatever `Lambda` is). The next question is local exchange of the rounded points (§271(b) loss per design).
