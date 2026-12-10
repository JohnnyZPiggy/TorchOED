# I1 Ball Catalogue — §182 Taylor vs §173 Bernstein `ball_certificate`

- Main SHA: `ac5f01491114663fb9ce05665c78152800b4e28c`
- CPU: AMD Ryzen 7 4800H with Radeon Graphics
- Python: 3.14.6 · PyTorch: 2.15.0+cpu · threads: 8
- Command: `.venv\Scripts\python.exe reports/i1-catalogue-ball-cert-taylor/run.py`
- Total wall time: 2172.61 s

## Per-criterion medians and ≥ 0.99 counts

| Crit | Bernstein (old depth) | Taylor L=3 | Taylor L=4 | Taylor L=5 | Taylor L=6 | ≥ 0.99 at L=6 |
|---|---:|---:|---:|---:|---:|---:|
| D | 0.158440 | 0.073386 | 0.240580 | 0.443431 (4/5) | 0.563461 (3/5) | 0/5 |
| A | 0.132309 | 0.058782 | 0.153641 | 0.375681 (4/5) | 0.473420 (3/5) | 0/5 |
| I | 0.179720 | 0.089083 | 0.259450 | 0.483084 (4/5) | 0.604147 (3/5) | 0/5 |

## Per-design results

| ID | k | Crit | Bern. (old/rescore) | Taylor L=3 (eff / s) | Taylor L=4 (eff / s) | Taylor L=5 (eff / s) | Taylor L=6 (eff / s) |
|---|---:|---|---:|---|---|---|---|
| ball5-k2-quadratic-D | 2 | D | 0.151257 (L=3, match) | 0.122300 (0.01s) | 0.240613 (0.01s) | 0.319556 (0.02s) | 0.347406 (0.03s) |
| ball5-k2-quadratic-A | 2 | A | 0.092644 (L=3, match) | 0.073930 (0.01s) | 0.153641 (0.02s) | 0.212016 (0.02s) | 0.233713 (0.03s) |
| ball5-k2-quadratic-I | 2 | I | 0.164616 (L=3, match) | 0.133503 (0.01s) | 0.259450 (0.02s) | 0.341792 (0.01s) | 0.370524 (0.02s) |
| ball5-k3-quadratic-D | 3 | D | 0.179600 (L=3, match) | 0.091278 (0.01s) | 0.252917 (0.02s) | 0.451943 (0.04s) | 0.563461 (0.32s) |
| ball5-k3-quadratic-A | 3 | A | 0.132309 (L=3, match) | 0.065389 (0.01s) | 0.190810 (0.02s) | 0.364829 (0.04s) | 0.473420 (0.38s) |
| ball5-k3-quadratic-I | 3 | I | 0.205625 (L=3, match) | 0.106160 (0.01s) | 0.285864 (0.02s) | 0.493684 (0.03s) | 0.604147 (0.31s) |
| ball5-k4-quadratic-D | 4 | D | 0.171779 (L=3, match) | 0.073386 (0.02s) | 0.240580 (0.04s) | 0.558923 (0.52s) | 0.835220 (15.58s) |
| ball5-k4-quadratic-A | 4 | A | 0.140563 (L=3, match) | 0.058782 (0.02s) | 0.199879 (0.05s) | 0.499810 (0.69s) | 0.799878 (19.46s) |
| ball5-k4-quadratic-I | 4 | I | 0.203891 (L=3, match) | 0.089083 (0.01s) | 0.281186 (0.04s) | 0.610094 (0.52s) | 0.862238 (15.13s) |
| ball5-k5-quadratic-D | 5 | D | 0.158440 (L=3, match) | 0.045896 (0.03s) | 0.161365 (1.16s) | 0.434919 (13.88s) | SKIPPED_TIME (300s) |
| ball5-k5-quadratic-A | 5 | A | 0.133544 (L=3, match) | 0.037888 (0.06s) | 0.136083 (2.53s) | 0.386532 (24.69s) | SKIPPED_TIME (300s) |
| ball5-k5-quadratic-I | 5 | I | 0.179720 (L=3, match) | 0.053012 (0.05s) | 0.182952 (1.97s) | 0.472483 (23.23s) | SKIPPED_TIME (300s) |
| ball5-k6-quadratic-D | 6 | D | 0.034483 (L=2, match) | 0.030894 (0.20s) | 0.113094 (20.64s) | SKIPPED_TIME (300s) | SKIPPED_TIME (0s) |
| ball5-k6-quadratic-A | 6 | A | 0.029178 (L=2, match) | 0.026126 (0.28s) | 0.096910 (28.50s) | SKIPPED_TIME (300s) | SKIPPED_TIME (0s) |
| ball5-k6-quadratic-I | 6 | I | 0.038453 (L=2, match) | 0.034465 (0.25s) | 0.124943 (22.69s) | SKIPPED_TIME (300s) | SKIPPED_TIME (0s) |

Float64 bounds (`docs/P4_GATE.md` §173, §182), not interval certificates. Each `(design, depth)` call has a 300 s (5 min) timeout; if depth `L` hits `SKIPPED_TIME`, deeper levels `> L` are also marked `SKIPPED_TIME` because `_ball_taylor_max` evaluates levels `0..depth` sequentially.
