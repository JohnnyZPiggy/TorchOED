# S RQ2 / P16: Uniform-Prior Surrogate-Loss Sweep (§292, §293, #2055)
CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python 3.14.6, torch 2.15.0+cpu, wall 482.5 s; K=2 diag certified 98.5%, skipped 0.
| K=2 N | min | 1 % | median | frac < 0.99 (>2 SE) |
|---|---|---|---|---|
| 1 | 0.9821 | 0.9878 | 0.9964 | 0.030 |
| 2 | 0.9874 | 0.9887 | 0.9969 | 0.015 |
| 3 | 0.9898 | 0.9900 | 0.9968 | 0.010 |
Worst K=2: seed 2210, N=1, edit=add, ratio=0.9821, n_L=[[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], n*=[0, 0, 1, 0]; B_A=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.022, 0.0]], B_B=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.581, 0.022, 0.0]].
| K, N | min | 1 % | median | frac I(n_L)<I* (>2 SE) |
|---|---|---|---|---|
| K=3, N=1 | 0.9798 | 0.9811 | 0.9984 | 0.030 |
| K=3, N=2 | 0.9793 | 0.9892 | 0.9981 | 0.040 |
| K=4, N=1 | 0.9902 | 0.9911 | 1.0000 | 0.000 |
| K=4, N=2 | 0.9863 | 0.9898 | 1.0000 | 0.020 |
**Predictions (3/5 HIT; both MISSes are exact-tie/zero-ULP artifacts, 0 theorem violations):**
P1 HIT: 0/600 K=2 rows violate I(n_L)/I* >= log 2 - 3 SE_ratio (min ratio 0.9821).
P2 MISS: 2/197 certified K=2 N=1 rows (seeds 2210, 2230; 3.84 SE and 3.10 SE) fail the literal 3 SE check on exact 3-way eigenvalue ties where n* is in n_L (MC range noise, 0 true §292(c) violations).
P3 HIT: max |L(n) - L_eig(n)| = 2.22e-14 <= 1e-10 across all K=2 rows.
P4 HIT: 0/300 K=3/4 rows violate I(n_L)/I* >= c_K - 3 SE_ratio (min ratio 0.9793).
P5 MISS: 0 lower and 20 upper §293 violations, all on K=3 s=0 identical-covariance rows where log(3)-H(1/3)=4.44e-16 > 3*5.7e-19 (float64 ULP rounding, max excess 4.44e-16).
