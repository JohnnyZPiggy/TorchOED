# I1 Ball Catalogue — Grid-Free `ball_certificate` Results

Commit `642f6013` · CPU: AMD Ryzen 7 4800H with Radeon Graphics · Python 3.14.6 · PyTorch 2.15.0+cpu · threads: 8 · total: 50.90 s.

| ID | k | Crit | Depth | Status | Cat. Value | Cert. Value | Upper | Ball Eff. Bound | Grid Eff. Bound | Seconds |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| ball5-k2-quadratic-D | 2 | D | 3 | PASS | -10.01695386 | -10.01695386 | 39.66745525 | 0.151257 | 0.999999 | 0.01 |
| ball5-k2-quadratic-A | 2 | A | 3 | PASS | -65.40767648 | -65.40767648 | 706.01337097 | 0.092644 | 0.999999 | 0.00 |
| ball5-k2-quadratic-I | 2 | I | 3 | PASS | -5.12439937 | -5.12439937 | 31.12944416 | 0.164616 | 1.000000 | 0.00 |
| ball5-k3-quadratic-D | 3 | D | 3 | PASS | -22.08085734 | -22.08085734 | 55.67926314 | 0.179600 | 0.999999 | 0.01 |
| ball5-k3-quadratic-A | 3 | A | 3 | PASS | -153.21568716 | -153.21568716 | 1158.01755884 | 0.132309 | 0.999999 | 0.00 |
| ball5-k3-quadratic-I | 3 | I | 3 | PASS | -7.70282548 | -7.70282548 | 37.46056755 | 0.205625 | 1.000000 | 0.00 |
| ball5-k4-quadratic-D | 4 | D | 3 | PASS | -37.12846514 | -37.12846514 | 87.32147533 | 0.171779 | 0.999999 | 0.03 |
| ball5-k4-quadratic-A | 4 | A | 3 | PASS | -263.47334477 | -263.47334477 | 1874.40926769 | 0.140563 | 0.999999 | 0.03 |
| ball5-k4-quadratic-I | 4 | I | 3 | PASS | -10.58477197 | -10.58477197 | 51.91388286 | 0.203891 | 0.999999 | 0.03 |
| ball5-k5-quadratic-D | 5 | D | 3 | PASS | -60.67923733 | -60.67923733 | 132.54221690 | 0.158440 | 0.999999 | 0.78 |
| ball5-k5-quadratic-A | 5 | A | 3 | PASS | -550.34906169 | -550.34906169 | 4121.11820954 | 0.133544 | 0.999999 | 0.76 |
| ball5-k5-quadratic-I | 5 | I | 3 | PASS | -16.06444671 | -16.06444671 | 89.38601641 | 0.179720 | 0.999999 | 0.77 |
| ball5-k6-quadratic-D | 6 | D | 2 | PASS | -90.81473150 | -90.81473150 | 812.00060150 | 0.034483 | 0.999999 | 0.47 |
| ball5-k6-quadratic-A | 6 | A | 2 | PASS | -1029.32633379 | -1029.32633379 | 35277.48633854 | 0.029178 | 0.999999 | 0.49 |
| ball5-k6-quadratic-I | 6 | I | 2 | PASS | -22.76919961 | -22.76919961 | 592.13816996 | 0.038453 | 0.999999 | 0.48 |

These are float64 bounds (`docs/P4_GATE.md` §173), not interval certificates; `depth` controls the overestimation gap at rate O(2^-depth).
