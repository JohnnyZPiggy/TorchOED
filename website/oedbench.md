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
