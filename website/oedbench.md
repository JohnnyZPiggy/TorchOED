# OEDBench certified design catalogue

Continuous D-, A- and I-optimal designs for the full quadratic model on the cube [-1, 1]^k. Each design carries a certified lower bound on its efficiency relative to the best design on the cube (P4_GATE §166 Bernstein box bound), rounded down to 9 decimals.

| id | k | criterion | value | efficiency ≥ | support points | source |
|---|---:|---|---:|---:|---:|---|
| cube-k1-quad-D | 1 | D | -1.909542505 | 1.000000000 | 3 | reused |
| cube-k1-quad-A | 1 | A | -8 | 0.999999999 | 3 | reused |
| cube-k1-quad-I | 1 | I | -2.133333333 | 0.999999999 | 3 | reused |
| cube-k2-quad-D | 2 | D | -4.471776419 | 0.999999999 | 9 | reused |
| cube-k2-quad-A | 2 | A | -17.89217184 | 0.999999999 | 9 | reused |
| cube-k2-quad-I | 2 | I | -3.58621576 | 0.999999999 | 9 | reused |
| cube-k3-quad-D | 3 | D | -7.455395909 | 0.999999999 | 27 | reused |
| cube-k3-quad-A | 3 | A | -29.9254755 | 0.999999999 | 27 | reused |
| cube-k3-quad-I | 3 | I | -5.275409587 | 0.999999999 | 27 | reused |
| cube-k4-quad-D | 4 | D | -10.74409872 | 0.999999999 | 75 | reused |
| cube-k4-quad-A | 4 | A | -43.84194451 | 0.999999999 | 81 | reused |
| cube-k4-quad-I | 4 | I | -7.163453067 | 0.999999999 | 81 | reused |
| cube-k5-quad-D | 5 | D | -14.26998258 | 0.999999998 | 205 | reused |
| cube-k5-quad-A | 5 | A | -59.50470735 | 0.999999998 | 237 | reused |
| cube-k5-quad-I | 5 | I | -9.232581693 | 0.999999999 | 239 | reused |
| cube-k6-quad-D | 6 | D | -17.98913992 | 0.999999999 | 524 | computed |
| cube-k6-quad-A | 6 | A | -76.8272289 | 0.999999999 | 678 | computed |
| cube-k6-quad-I | 6 | I | -11.47324455 | 0.999999998 | 663 | computed |

`value` is log det M for D and −tr(B M⁻¹) for A and I (B = uniform cube moments for I). Bounds are float64 Bernstein bounds, not interval certificates. Rows marked reused are copied from an earlier committed run with its git SHA.

Catalogue run: source `790ca6963c28`, AMD Ryzen 7 4800H with Radeon Graphics, Python 3.14.6, torch 2.15.0+cpu, threads 1, 553 s. Supports, weights and provenance: [reports/i1-catalogue/catalogue.json](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue/catalogue.json).

## Finite-candidate catalogue v1

D-, A- and I-optimal approximate designs on finite candidate sets: 3-level grids {−1, 0, 1}^k (linear, interaction and quadratic models) and {q, 4} simplex lattices (Scheffé linear and quadratic models). Each design carries the equivalence-theorem lower bound on its efficiency relative to the best design on the same candidate set, rounded down to 9 decimals.

| id | m | p | criterion | value | efficiency ≥ | support points |
|---|---:|---:|---|---:|---:|---:|
| grid3-k2-linear-D | 9 | 3 | D | -4.440892099e-16 | 0.999999999 | 4 |
| grid3-k2-linear-A | 9 | 3 | A | -3 | 0.999999999 | 4 |
| grid3-k2-linear-I | 9 | 3 | I | -2.333333333 | 0.999999247 | 4 |
| grid3-k2-interaction-D | 9 | 4 | D | 0 | 1.000000000 | 4 |
| grid3-k2-interaction-A | 9 | 4 | A | -4 | 1.000000000 | 4 |
| grid3-k2-interaction-I | 9 | 4 | I | -2.777777778 | 1.000000000 | 4 |
| grid3-k2-quadratic-D | 9 | 6 | D | -4.471776419 | 0.999999084 | 9 |
| grid3-k2-quadratic-A | 9 | 6 | A | -17.89217184 | 0.999999490 | 9 |
| grid3-k2-quadratic-I | 9 | 6 | I | -5.920315194 | 0.999999561 | 9 |
| grid3-k3-linear-D | 27 | 4 | D | 0 | 1.000000000 | 4 |
| grid3-k3-linear-A | 27 | 4 | A | -4 | 1.000000000 | 4 |
| grid3-k3-linear-I | 27 | 4 | I | -3 | 1.000000000 | 4 |
| grid3-k3-interaction-D | 27 | 7 | D | 0 | 1.000000000 | 8 |
| grid3-k3-interaction-A | 27 | 7 | A | -7 | 1.000000000 | 8 |
| grid3-k3-interaction-I | 27 | 7 | I | -4.333333333 | 0.999999278 | 8 |
| grid3-k3-quadratic-D | 27 | 10 | D | -7.455395909 | 0.999999105 | 26 |
| grid3-k3-quadratic-A | 27 | 10 | A | -29.9254755 | 0.999999034 | 15 |
| grid3-k3-quadratic-I | 27 | 10 | I | -9.645097358 | 0.999999123 | 26 |
| grid3-k4-linear-D | 81 | 5 | D | -3.114841718e-12 | 0.999999154 | 15 |
| grid3-k4-linear-A | 81 | 5 | A | -5 | 0.999999136 | 15 |
| grid3-k4-linear-I | 81 | 5 | I | -3.666666667 | 0.999999109 | 15 |
| grid3-k4-interaction-D | 81 | 11 | D | -1.658007065e-12 | 0.999999113 | 16 |
| grid3-k4-interaction-A | 81 | 11 | A | -11 | 0.999999023 | 16 |
| grid3-k4-interaction-I | 81 | 11 | I | -6.333333333 | 0.999999255 | 16 |
| grid3-k4-quadratic-D | 81 | 15 | D | -10.74409872 | 0.999999012 | 69 |
| grid3-k4-quadratic-A | 81 | 15 | A | -43.84194451 | 0.999999031 | 70 |
| grid3-k4-quadratic-I | 81 | 15 | I | -14.112571 | 0.999999050 | 68 |
| grid3-k5-linear-D | 243 | 6 | D | -3.658184866e-12 | 0.999999257 | 21 |
| grid3-k5-linear-A | 243 | 6 | A | -6 | 0.999999259 | 8 |
| grid3-k5-linear-I | 243 | 6 | I | -4.333333333 | 0.999999561 | 8 |
| grid3-k5-interaction-D | 243 | 16 | D | 0 | 1.000000000 | 16 |
| grid3-k5-interaction-A | 243 | 16 | A | -16 | 1.000000000 | 16 |
| grid3-k5-interaction-I | 243 | 16 | I | -8.777777778 | 1.000000000 | 16 |
| grid3-k5-quadratic-D | 243 | 21 | D | -14.26998258 | 0.999999002 | 157 |
| grid3-k5-quadratic-A | 243 | 21 | A | -59.50470735 | 0.999999098 | 163 |
| grid3-k5-quadratic-I | 243 | 21 | I | -19.28283768 | 0.999999069 | 163 |
| grid3-k6-linear-D | 729 | 7 | D | -7.569500582e-12 | 0.999999043 | 42 |
| grid3-k6-linear-A | 729 | 7 | A | -7 | 0.999999187 | 42 |
| grid3-k6-linear-I | 729 | 7 | I | -5 | 0.999999048 | 42 |
| grid3-k6-interaction-D | 729 | 22 | D | -2.428146573e-11 | 0.999999041 | 62 |
| grid3-k6-interaction-A | 729 | 22 | A | -22 | 0.999999001 | 63 |
| grid3-k6-interaction-I | 729 | 22 | I | -11.66666667 | 0.999999025 | 63 |
| grid3-k6-quadratic-D | 729 | 28 | D | -17.98913992 | 0.999999038 | 326 |
| grid3-k6-quadratic-A | 729 | 28 | A | -76.8272289 | 0.999999034 | 375 |
| grid3-k6-quadratic-I | 729 | 28 | I | -25.1273588 | 0.999999030 | 352 |
| grid3-k7-linear-D | 2187 | 8 | D | 0 | 1.000000000 | 8 |
| grid3-k7-linear-A | 2187 | 8 | A | -8 | 1.000000000 | 8 |
| grid3-k7-linear-I | 2187 | 8 | I | -5.666666667 | 1.000000000 | 8 |
| grid3-k7-interaction-D | 2187 | 29 | D | -4.650813068e-11 | 0.999999079 | 122 |
| grid3-k7-interaction-A | 2187 | 29 | A | -29 | 0.999999053 | 122 |
| grid3-k7-interaction-I | 2187 | 29 | I | -15 | 0.999999030 | 121 |
| grid3-k7-quadratic-D | 2187 | 36 | D | -21.87106256 | 0.999999000 | 605 |
| grid3-k7-quadratic-A | 2187 | 36 | A | -95.74873917 | 0.999999006 | 718 |
| grid3-k7-quadratic-I | 2187 | 36 | I | -31.62449027 | 0.999999018 | 671 |
| grid3-k8-linear-D | 6561 | 9 | D | -1.011812856e-11 | 0.999999050 | 114 |
| grid3-k8-linear-A | 6561 | 9 | A | -9 | 0.999999039 | 120 |
| grid3-k8-linear-I | 6561 | 9 | I | -6.333333333 | 0.999999159 | 132 |
| grid3-k8-interaction-D | 6561 | 37 | D | -6.948464026e-11 | 0.999999012 | 223 |
| grid3-k8-interaction-A | 6561 | 37 | A | -37 | 0.999999014 | 229 |
| grid3-k8-interaction-I | 6561 | 37 | I | -18.77777778 | 0.999999041 | 227 |
| grid3-k8-quadratic-D | 6561 | 45 | D | -25.89340713 | 0.999999037 | 1098 |
| grid3-k8-quadratic-A | 6561 | 45 | A | -116.2235064 | 0.999999020 | 1306 |
| grid3-k8-quadratic-I | 6561 | 45 | I | -38.75719523 | 0.999999020 | 1240 |
| simplex4-q3-scheffe-linear-D | 15 | 3 | D | -3.295836866 | 0.999999999 | 3 |
| simplex4-q3-scheffe-linear-A | 15 | 3 | A | -9 | 0.999999999 | 3 |
| simplex4-q3-scheffe-linear-I | 15 | 3 | I | -1.875 | 0.999999999 | 3 |
| simplex4-q3-scheffe-quadratic-D | 15 | 6 | D | -19.06832298 | 0.999999999 | 6 |
| simplex4-q3-scheffe-quadratic-A | 15 | 6 | A | -441 | 0.999999999 | 6 |
| simplex4-q3-scheffe-quadratic-I | 15 | 6 | I | -4.699169369 | 0.999999999 | 6 |
| simplex4-q4-scheffe-linear-D | 35 | 4 | D | -5.545177444 | 1.000000000 | 4 |
| simplex4-q4-scheffe-linear-A | 35 | 4 | A | -16 | 1.000000000 | 4 |
| simplex4-q4-scheffe-linear-I | 35 | 4 | I | -2.2 | 1.000000000 | 4 |
| simplex4-q4-scheffe-quadratic-D | 35 | 10 | D | -39.66138326 | 0.999999999 | 10 |
| simplex4-q4-scheffe-quadratic-A | 35 | 10 | A | -1476.265845 | 0.999999499 | 10 |
| simplex4-q4-scheffe-quadratic-I | 35 | 10 | I | -7.264179953 | 0.999999213 | 10 |
| simplex4-q5-scheffe-linear-D | 70 | 5 | D | -8.047189562 | 0.999999999 | 5 |
| simplex4-q5-scheffe-linear-A | 70 | 5 | A | -25 | 0.999999999 | 5 |
| simplex4-q5-scheffe-linear-I | 70 | 5 | I | -2.5 | 0.999999999 | 5 |
| simplex4-q5-scheffe-quadratic-D | 70 | 15 | D | -68.34664024 | 0.999999999 | 15 |
| simplex4-q5-scheffe-quadratic-A | 70 | 15 | A | -3674.24225 | 0.999999584 | 15 |
| simplex4-q5-scheffe-quadratic-I | 70 | 15 | I | -10.29623255 | 0.999999537 | 15 |
| simplex4-q6-scheffe-linear-D | 126 | 6 | D | -10.75055682 | 1.000000000 | 6 |
| simplex4-q6-scheffe-linear-A | 126 | 6 | A | -36 | 1.000000000 | 6 |
| simplex4-q6-scheffe-linear-I | 126 | 6 | I | -2.785714286 | 0.999999999 | 6 |
| simplex4-q6-scheffe-quadratic-D | 126 | 21 | D | -105.523802 | 0.999999999 | 21 |
| simplex4-q6-scheffe-quadratic-A | 126 | 21 | A | -7655.4545 | 0.999999066 | 21 |
| simplex4-q6-scheffe-quadratic-I | 126 | 21 | I | -13.79524887 | 0.999999241 | 21 |
| simplex4-q7-scheffe-linear-D | 210 | 7 | D | -13.62137104 | 0.999999999 | 7 |
| simplex4-q7-scheffe-linear-A | 210 | 7 | A | -49 | 0.999999999 | 7 |
| simplex4-q7-scheffe-linear-I | 210 | 7 | I | -3.0625 | 0.999999999 | 7 |
| simplex4-q7-scheffe-quadratic-D | 210 | 28 | D | -151.5260895 | 0.999999999 | 28 |
| simplex4-q7-scheffe-quadratic-A | 210 | 28 | A | -14161 | 0.999999941 | 28 |
| simplex4-q7-scheffe-quadratic-I | 210 | 28 | I | -17.75999566 | 0.999999036 | 28 |
| simplex4-q8-scheffe-linear-D | 330 | 8 | D | -16.63553233 | 1.000000000 | 8 |
| simplex4-q8-scheffe-linear-A | 330 | 8 | A | -64 | 1.000000000 | 8 |
| simplex4-q8-scheffe-linear-I | 330 | 8 | I | -3.333333333 | 0.999999999 | 8 |
| simplex4-q8-scheffe-quadratic-D | 330 | 36 | D | -206.639166 | 0.999999999 | 36 |
| simplex4-q8-scheffe-quadratic-A | 330 | 36 | A | -24050.21533 | 0.999999014 | 36 |
| simplex4-q8-scheffe-quadratic-I | 330 | 36 | I | -22.18756459 | 0.999999042 | 36 |

Catalogue v1 run: source `9e599f1e9934`, AMD Ryzen 7 4800H with Radeon Graphics, Python 3.14.6, torch 2.15.0+cpu, threads 8, 55 s. Certificates hold on the finite candidate set, not on the continuous region. Supports and weights: [reports/i1-catalogue-grid/catalogue.json](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-grid/catalogue.json).

## Catalogue v2: ball grid

D-, A- and I-optimal approximate designs on 5-level grid points inside the unit ball, k = 2–6, linear / interaction / quadratic models.

| id | m | p | criterion | value | efficiency ≥ | support points |
|---|---:|---:|---|---:|---:|---:|
| ball5-k2-linear-D | 13 | 3 | D | -1.386294361 | 0.999999999 | 4 |
| ball5-k2-linear-A | 13 | 3 | A | -5 | 0.999999475 | 4 |
| ball5-k2-linear-I | 13 | 3 | I | -2.076923077 | 0.999999638 | 4 |
| ball5-k2-interaction-D | 13 | 4 | D | -5.375278408 | 0.999999083 | 8 |
| ball5-k2-interaction-A | 13 | 4 | A | -25 | 1.000000000 | 4 |
| ball5-k2-interaction-I | 13 | 4 | I | -3.044846557 | 0.999999265 | 8 |
| ball5-k2-quadratic-D | 13 | 6 | D | -10.01695386 | 0.999999096 | 9 |
| ball5-k2-quadratic-A | 13 | 6 | A | -65.40767648 | 0.999999439 | 9 |
| ball5-k2-quadratic-I | 13 | 6 | I | -5.124399372 | 0.999999608 | 9 |
| ball5-k3-linear-D | 33 | 4 | D | -3.295836866 | 0.999999331 | 6 |
| ball5-k3-linear-A | 33 | 4 | A | -10 | 0.999999330 | 6 |
| ball5-k3-linear-I | 33 | 4 | I | -2.772727273 | 0.999999104 | 6 |
| ball5-k3-interaction-D | 33 | 7 | D | -12.47664925 | 1.000000000 | 8 |
| ball5-k3-interaction-A | 33 | 7 | A | -61 | 0.999999185 | 8 |
| ball5-k3-interaction-I | 33 | 7 | I | -4.454545455 | 0.999999084 | 8 |
| ball5-k3-quadratic-D | 33 | 10 | D | -22.08085734 | 0.999999393 | 15 |
| ball5-k3-quadratic-A | 33 | 10 | A | -153.2156872 | 0.999999247 | 15 |
| ball5-k3-quadratic-I | 33 | 10 | I | -7.702825483 | 0.999999571 | 15 |
| ball5-k4-linear-D | 89 | 5 | D | -5.545177444 | 0.999999236 | 21 |
| ball5-k4-linear-A | 89 | 5 | A | -17 | 0.999999174 | 21 |
| ball5-k4-linear-I | 89 | 5 | I | -3.786516854 | 0.999999150 | 21 |
| ball5-k4-interaction-D | 89 | 11 | D | -22.18070978 | 0.999999179 | 16 |
| ball5-k4-interaction-A | 89 | 11 | A | -113 | 0.999999365 | 16 |
| ball5-k4-interaction-I | 89 | 11 | I | -6.213483146 | 0.999999324 | 16 |
| ball5-k4-quadratic-D | 89 | 15 | D | -37.12846514 | 0.999999148 | 25 |
| ball5-k4-quadratic-A | 89 | 15 | A | -263.4733448 | 0.999999054 | 25 |
| ball5-k4-quadratic-I | 89 | 15 | I | -10.58477197 | 0.999999290 | 25 |
| ball5-k5-linear-D | 221 | 6 | D | -8.047189562 | 0.999999076 | 54 |
| ball5-k5-linear-A | 221 | 6 | A | -26 | 0.999999036 | 46 |
| ball5-k5-linear-I | 221 | 6 | I | -4.902714932 | 0.999999018 | 48 |
| ball5-k5-interaction-D | 221 | 16 | D | -40.88133302 | 0.999999009 | 79 |
| ball5-k5-interaction-A | 221 | 16 | A | -292.6666667 | 0.999999069 | 79 |
| ball5-k5-interaction-I | 221 | 16 | I | -10.63423831 | 0.999999030 | 76 |
| ball5-k5-quadratic-D | 221 | 21 | D | -60.67923733 | 0.999999014 | 90 |
| ball5-k5-quadratic-A | 221 | 21 | A | -550.3490617 | 0.999999007 | 90 |
| ball5-k5-quadratic-I | 221 | 21 | I | -16.06444671 | 0.999999102 | 90 |
| ball5-k6-linear-D | 485 | 7 | D | -10.75055682 | 0.999999251 | 94 |
| ball5-k6-linear-A | 485 | 7 | A | -37 | 0.999999090 | 115 |
| ball5-k6-linear-I | 485 | 7 | I | -6.010309278 | 0.999999158 | 107 |
| ball5-k6-interaction-D | 485 | 22 | D | -66.08374863 | 0.999999015 | 206 |
| ball5-k6-interaction-A | 485 | 22 | A | -637 | 0.999999010 | 215 |
| ball5-k6-interaction-I | 485 | 22 | I | -16.21649485 | 0.999999042 | 209 |
| ball5-k6-quadratic-D | 485 | 28 | D | -90.8147315 | 0.999999002 | 220 |
| ball5-k6-quadratic-A | 485 | 28 | A | -1029.326334 | 0.999999020 | 215 |
| ball5-k6-quadratic-I | 485 | 28 | I | -22.76919961 | 0.999999009 | 218 |

Catalogue v2 run: source `2b82644f9bd1`, AMD Ryzen 7 4800H with Radeon Graphics, Python 3.14.6, torch 2.15.0+cpu, threads 8, 16 s. Certificates hold on the finite candidate set, not on the continuous region. Supports and weights: [reports/i1-catalogue-ball/catalogue.json](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-ball/catalogue.json).

## External R runners on catalogue v1

| runner | package | R | run id | source | MATCH | NO MATCH | CERT_VIOLATED | R_ERROR |
|---|---|---|---|---|---:|---:|---:|---:|
| od_REX | OptimalDesign 1.0.1 | R version 4.5.2 (2025-10-31) | 47537892096 | `4e58ce910ddc` | 93 | 6 | 0 | 0 |
| optFederov approximate | AlgDesign 1.2.1.2 | R version 4.5.2 (2025-10-31) | 47593645734 | `1ce5308d45a6` | 52 | 47 | 0 | 0 |

MATCH: efficiency ratio ≥ 1 − 1e-6 against the certified TorchOED design; CERT_VIOLATED: the R design exceeds the certified bound beyond 1e-9 relative. [od_REX summary](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-grid-r/summary.md) · [optFederov approximate summary](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-grid-algdesign/summary.md).

## External R runners on catalogue v2 (ball grid)

| runner | package | R | run id | source | MATCH | NO MATCH | CERT_VIOLATED | R_ERROR |
|---|---|---|---|---|---:|---:|---:|---:|
| od_REX t.max = 60 | OptimalDesign 1.0.1 | R version 4.5.2 (2025-10-31) | 47882100764 | `58218ec93811` | 45 | 0 | 0 | 0 |
| optFederov approximate (ball) | AlgDesign 1.2.1.2 | R version 4.5.2 (2025-10-31) | 47912573559 | `50cbf549f54a` | 23 | 22 | 0 | 0 |

MATCH: efficiency ratio ≥ 1 − 1e-6 against the certified TorchOED design; CERT_VIOLATED: the R design exceeds the certified bound beyond 1e-9 relative. [od_REX t.max = 60 summary](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-ball-r/summary.md) · [optFederov approximate (ball) summary](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-ball-algdesign/summary.md).

## Grid-free certificates on the continuous unit ball (catalogue v2, quadratic)

| id | criterion | depth | value | grid efficiency bound | continuous-ball efficiency bound | seconds |
|---|---|---:|---:|---:|---:|---:|
| `ball5-k2-quadratic-D` | D | 3 | -10.01695386 | 0.999999096 | 0.151257497 | 0.00531 |
| `ball5-k2-quadratic-A` | A | 3 | -65.40767648 | 0.999999439 | 0.092643679 | 0.00402 |
| `ball5-k2-quadratic-I` | I | 3 | -5.124399372 | 0.999999608 | 0.164615832 | 0.00317 |
| `ball5-k3-quadratic-D` | D | 3 | -22.08085734 | 0.999999393 | 0.179600077 | 0.00561 |
| `ball5-k3-quadratic-A` | A | 3 | -153.2156872 | 0.999999247 | 0.132308604 | 0.00485 |
| `ball5-k3-quadratic-I` | I | 3 | -7.702825483 | 0.999999571 | 0.205624900 | 0.00302 |
| `ball5-k4-quadratic-D` | D | 3 | -37.12846514 | 0.999999148 | 0.171779049 | 0.0278 |
| `ball5-k4-quadratic-A` | A | 3 | -263.4733448 | 0.999999054 | 0.140563402 | 0.0319 |
| `ball5-k4-quadratic-I` | I | 3 | -10.58477197 | 0.999999290 | 0.203890970 | 0.026 |
| `ball5-k5-quadratic-D` | D | 3 | -60.67923733 | 0.999999014 | 0.158440084 | 0.779 |
| `ball5-k5-quadratic-A` | A | 3 | -550.3490617 | 0.999999007 | 0.133543624 | 0.762 |
| `ball5-k5-quadratic-I` | I | 3 | -16.06444671 | 0.999999102 | 0.179719908 | 0.774 |
| `ball5-k6-quadratic-D` | D | 2 | -90.8147315 | 0.999999002 | 0.034482733 | 0.468 |
| `ball5-k6-quadratic-A` | A | 2 | -1029.326334 | 0.999999020 | 0.029177995 | 0.493 |
| `ball5-k6-quadratic-I` | I | 2 | -22.76919961 | 0.999999009 | 0.038452511 | 0.484 |

Float64 Bernstein bounds on the unit ball (P4 gate §173), not interval certificates; run: source `642f60133850`, AMD Ryzen 7 4800H with Radeon Graphics, torch 2.15.0+cpu, threads 8, 51 s. [summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-ball-cert/summary.md).

## Grid-free certificates on the continuous simplex (catalogue v1, Scheffé quadratic)

| id | criterion | q | depth | value | lattice efficiency bound | continuous-simplex efficiency bound | seconds | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `simplex4-q3-scheffe-quadratic-D` | D | 3 | 4 | -19.06832298 | 0.999999999 | 0.999999999 | 0.00732 |  |
| `simplex4-q3-scheffe-quadratic-A` | A | 3 | NOT_RUN | NOT_RUN | 0.999999999 | NOT_RUN | NOT_RUN | A-criterion is basis-dependent (Scheffé vs polynomial_features) |
| `simplex4-q3-scheffe-quadratic-I` | I | 3 | 4 | -4.699169369 | 0.999999999 | 0.999999999 | 0.00541 |  |
| `simplex4-q4-scheffe-quadratic-D` | D | 4 | 3 | -39.66138326 | 0.999999999 | 0.999999999 | 0.00942 |  |
| `simplex4-q4-scheffe-quadratic-A` | A | 4 | NOT_RUN | NOT_RUN | 0.999999499 | NOT_RUN | NOT_RUN | A-criterion is basis-dependent (Scheffé vs polynomial_features) |
| `simplex4-q4-scheffe-quadratic-I` | I | 4 | 3 | -7.264179953 | 0.999999213 | 0.999999213 | 0.00695 |  |
| `simplex4-q5-scheffe-quadratic-D` | D | 5 | 2 | -68.34664024 | 0.999999999 | 0.999999999 | 0.011 |  |
| `simplex4-q5-scheffe-quadratic-A` | A | 5 | NOT_RUN | NOT_RUN | 0.999999584 | NOT_RUN | NOT_RUN | A-criterion is basis-dependent (Scheffé vs polynomial_features) |
| `simplex4-q5-scheffe-quadratic-I` | I | 5 | 2 | -10.29623255 | 0.999999537 | 0.999999536 | 0.00965 |  |
| `simplex4-q6-scheffe-quadratic-D` | D | 6 | 2 | -105.523802 | 0.999999999 | 0.999999999 | 0.124 |  |
| `simplex4-q6-scheffe-quadratic-A` | A | 6 | NOT_RUN | NOT_RUN | 0.999999066 | NOT_RUN | NOT_RUN | A-criterion is basis-dependent (Scheffé vs polynomial_features) |
| `simplex4-q6-scheffe-quadratic-I` | I | 6 | 2 | -13.79524887 | 0.999999241 | 0.999999238 | 0.118 |  |
| `simplex4-q7-scheffe-quadratic-D` | D | 7 | 2 | -151.5260895 | 0.999999999 | 0.999999999 | 0.413 |  |
| `simplex4-q7-scheffe-quadratic-A` | A | 7 | NOT_RUN | NOT_RUN | 0.999999941 | NOT_RUN | NOT_RUN | A-criterion is basis-dependent (Scheffé vs polynomial_features) |
| `simplex4-q7-scheffe-quadratic-I` | I | 7 | 2 | -17.75999566 | 0.999999036 | 0.999999036 | 0.384 |  |
| `simplex4-q8-scheffe-quadratic-D` | D | 8 | NOT_RUN | NOT_RUN | 0.999999999 | NOT_RUN | NOT_RUN | k = 7 exceeds simplex_certificate's k ≤ 6 |
| `simplex4-q8-scheffe-quadratic-A` | A | 8 | NOT_RUN | NOT_RUN | 0.999999014 | NOT_RUN | NOT_RUN | k = 7 exceeds simplex_certificate's k ≤ 6 |
| `simplex4-q8-scheffe-quadratic-I` | I | 8 | NOT_RUN | NOT_RUN | 0.999999042 | NOT_RUN | NOT_RUN | k = 7 exceeds simplex_certificate's k ≤ 6 |

Float64 Bernstein bounds on the standard simplex (P4 gate §173), not interval certificates; the A criterion is basis-dependent and is not run; run: source `ccd3de0bbe4a`, AMD Ryzen 7 4800H with Radeon Graphics, torch 2.15.0+cpu, threads 8, 33 s. [summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-simplex-cert/summary.md).

## Robust D-maximin designs certified over parameter boxes

Each certified interval `[exp(L), exp(U)]` brackets the true worst-case D-efficiency optimum over the candidate grid and the entire continuous parameter box (not only a finite scenario grid). Values are float64 bounds from `box_maximin_design(..., master="interior", whiten=True, eps=0.005, tol=1e-6)` (with §281 log-parameter bounds for Michaelis–Menten and exponential decay), not outward-rounded interval arithmetic.

| id | model | mode | box | grid | [exp(L), exp(U)] | rescore | published | boxes | rounds | sec | reason |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| `mm-1-10` | michaelis_menten | log | `[1.0, 10.0]` | 1/200 + pts (201) | `[0.973227, 0.978086]` | 0.977913 | 0.977990 | 317 | 11 | 88.04 | certified |
| `mm-0.1-1` | michaelis_menten | log | `[0.1, 1.0]` | 1/200 + pts (202) | `[0.836691, 0.840025]` | 0.838779 | 0.839248 | 52 | 10 | 18.29 | certified |
| `mm-0.1-10` | michaelis_menten | log | `[0.1, 10.0]` | 1/200 + pts (202) | `[0.790971, 0.794913]` | 0.794103 | 0.794550 | 520 | 12 | 168.22 | certified |
| `exp-1-5` | exp_decay | log | `[1.0, 5.0]` | 1/1000 + pts (1002) | `[0.786377, 0.789116]` | 0.787328 | 0.787541 | 27 | 7 | 458.26 | certified |
| `exp-1-20` | exp_decay | log | `[1.0, 20.0]` | 1/1000 + pts (1004) | `[0.689505, 0.692164]` | 0.689862 | 0.690912 | 50 | 8 | 424.83 | certified |
| `exp-0.5-4` | exp_decay | log | `[0.5, 4.0]` | 1/1000 + pts (1002) | `[0.775923, 0.779399]` | 0.777956 | 0.778659 | 34 | 8 | 234.06 | certified |
| `logistic-0_1-0_3` | logistic | direct | `[[0.0, 0.0], [1.0, 3.0]]` | [-1, 1] step 0.02 (101) | `[0.813692, 0.817754]` | 0.816427 | — | 807 | 16 | 143.64 | certified |
| `logistic-m0.5_0.5-2_3` | logistic | direct | `[[-0.5, 2.0], [0.5, 3.0]]` | [-1, 1] step 0.02 (101) | `[0.928756, 0.932805]` | 0.931472 | — | 346 | 15 | 67.37 | certified |
| `emax-0.1-0.5` | emax | direct | `[0.1, 0.5]` | [0, 1] step 0.01 (101) | `[0.929761, 0.933626]` | 0.933255 | — | 95 | 11 | 15.64 | certified |
| `emax-0.2-1` | emax | direct | `[0.2, 1.0]` | [0, 1] step 0.01 (101) | `[0.947235, 0.951746]` | 0.951457 | — | 164 | 11 | 26.84 | certified |

Run: source `a544927e5d04`, AMD Ryzen 7 4800H with Radeon Graphics, Python 3.14.6, torch 2.15.0+cpu, 1 thread/worker (3 workers, 589 s wall). [summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/i1-catalogue-robust/summary.md).
