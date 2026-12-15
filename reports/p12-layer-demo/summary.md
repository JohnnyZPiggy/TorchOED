# End-to-end learning through the P12 design layer

Run `python examples/p12_design_layer.py` from the repository root with TorchOED importable. The design layer is the §248 implementation at parent PR #1731 head `e76b263f7ac0d7a1ec4f32dc94a9d413fdcd64f`. The host CPU is an AMD Ryzen 7 4800H.

For nonzero θ, column scaling changes the D objective by a constant in the weights. The certified support and optimum weights are therefore invariant here, consistent with the near-zero weight derivative. The normalized prediction loss still depends on θ through its denominator.

CPU: AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD; OS: Windows-11-10.0.26300-SP0; Python 3.14.6; torch 2.15.0+cpu; main fb82fe1d7b6b1734b64094ebdcba114e6973b5; one CPU thread.

## Gradient checks

| theta | Certified | Autograd | Central difference | Relative error |
|---:|---|---:|---:|---:|
| 0.5 | True | -1.200288 | -1.2002880001 | 8.56006e-11 |
| 2.0 | True | -0.300072 | -0.300072000026 | 8.56002e-11 |

Initial weight derivative norm: 5.29588e-17.

## Gradient descent

Learning rate: 0.25.

| Step | theta | Loss | Certified | Support size |
|---:|---:|---:|---|---:|
| 0 | 2 | 0.37509 | True | 3 |
| 5 | 2.32460340921 | 0.29286604227 | True | 3 |
| 10 | 2.5653356447 | 0.247389937883 | True | 3 |
| 15 | 2.75947787385 | 0.217703002041 | True | 3 |
| 20 | 2.92358504843 | 0.196436717127 | True | 3 |
| 25 | 3.06654969153 | 0.180267129086 | True | 3 |
| 30 | 3.19373730312 | 0.167451521378 | True | 3 |
| 35 | 3.30865130937 | 0.156978552462 | True | 3 |
| 40 | 3.41371431449 | 0.148216547953 | True | 3 |

## Dense scan

| Result | theta | Loss |
|---|---:|---:|
| Best of 401 scan points | 4 | 0.110320588235 |
| Descent step 40 | 3.41371431449 | 0.148216547953 |

Wall time: 0.610 s.
