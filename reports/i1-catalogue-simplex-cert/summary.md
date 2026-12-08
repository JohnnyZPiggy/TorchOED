# I1 Simplex-Lattice Catalogue — Grid-Free `simplex_certificate` Results

Commit `ccd3de0b` · CPU: AMD Ryzen 7 4800H with Radeon Graphics · Python 3.14.6 · PyTorch 2.15.0+cpu · threads: 8 · total: 32.88 s.

| ID | q | k | Crit | Depth | Status | Cat. Value | Cert. Value | Upper | Simplex Eff. Bound | Lattice Eff. Bound | Seconds |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| simplex4-q3-scheffe-quadratic-D | 3 | 2 | D | 4 | PASS | -19.06832298 | -19.06832298 | 6.00000000 | 1.000000 | 1.000000 | 0.01 |
| simplex4-q3-scheffe-quadratic-A | 3 | 2 | A | — | NOT_RUN (A-criterion is basis-dependent (Scheffé vs polynomial_features)) | -441.00000000 | — | — | — | 1.000000 | 0.00 |
| simplex4-q3-scheffe-quadratic-I | 3 | 2 | I | 4 | PASS | -4.69916937 | -4.69916937 | 4.69916937 | 1.000000 | 1.000000 | 0.01 |
| simplex4-q4-scheffe-quadratic-D | 4 | 3 | D | 3 | PASS | -39.66138326 | -39.66138326 | 10.00000000 | 1.000000 | 1.000000 | 0.01 |
| simplex4-q4-scheffe-quadratic-A | 4 | 3 | A | — | NOT_RUN (A-criterion is basis-dependent (Scheffé vs polynomial_features)) | -1476.26584489 | — | — | — | 0.999999 | 0.00 |
| simplex4-q4-scheffe-quadratic-I | 4 | 3 | I | 3 | PASS | -7.26417995 | -7.26417995 | 7.26418567 | 0.999999 | 0.999999 | 0.01 |
| simplex4-q5-scheffe-quadratic-D | 5 | 4 | D | 2 | PASS | -68.34664024 | -68.34664024 | 15.00000000 | 1.000000 | 1.000000 | 0.01 |
| simplex4-q5-scheffe-quadratic-A | 5 | 4 | A | — | NOT_RUN (A-criterion is basis-dependent (Scheffé vs polynomial_features)) | -3674.24225025 | — | — | — | 1.000000 | 0.00 |
| simplex4-q5-scheffe-quadratic-I | 5 | 4 | I | 2 | PASS | -10.29623255 | -10.29623255 | 10.29623733 | 1.000000 | 1.000000 | 0.01 |
| simplex4-q6-scheffe-quadratic-D | 6 | 5 | D | 2 | PASS | -105.52380203 | -105.52380203 | 21.00000000 | 1.000000 | 1.000000 | 0.12 |
| simplex4-q6-scheffe-quadratic-A | 6 | 5 | A | — | NOT_RUN (A-criterion is basis-dependent (Scheffé vs polynomial_features)) | -7655.45450037 | — | — | — | 0.999999 | 0.00 |
| simplex4-q6-scheffe-quadratic-I | 6 | 5 | I | 2 | PASS | -13.79524887 | -13.79524887 | 13.79525937 | 0.999999 | 0.999999 | 0.12 |
| simplex4-q7-scheffe-quadratic-D | 7 | 6 | D | 2 | PASS | -151.52608945 | -151.52608945 | 28.00000000 | 1.000000 | 1.000000 | 0.41 |
| simplex4-q7-scheffe-quadratic-A | 7 | 6 | A | — | NOT_RUN (A-criterion is basis-dependent (Scheffé vs polynomial_features)) | -14161.00000000 | — | — | — | 1.000000 | 0.00 |
| simplex4-q7-scheffe-quadratic-I | 7 | 6 | I | 2 | PASS | -17.75999566 | -17.75999566 | 17.76001277 | 0.999999 | 0.999999 | 0.38 |
| simplex4-q8-scheffe-quadratic-D | 8 | 7 | D | — | NOT_RUN (k = 7 exceeds simplex_certificate's k ≤ 6) | -206.63916601 | — | — | — | 1.000000 | 0.00 |
| simplex4-q8-scheffe-quadratic-A | 8 | 7 | A | — | NOT_RUN (k = 7 exceeds simplex_certificate's k ≤ 6) | -24050.21533439 | — | — | — | 0.999999 | 0.00 |
| simplex4-q8-scheffe-quadratic-I | 8 | 7 | I | — | NOT_RUN (k = 7 exceeds simplex_certificate's k ≤ 6) | -22.18756459 | — | — | — | 0.999999 | 0.00 |

Float64 Bernstein bounds (P4 gate §173), not interval certificates; gap O(4^-depth); A not run (basis-dependent).
