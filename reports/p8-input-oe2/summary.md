# §242 second-order output-error input spectrum

AMD Ryzen 7 4800H, Python 3.14.6, torch 2.15.0+cpu, one torch thread. Command: `python reports/p8-input-oe2/bench.py`. Frozen driver: `989a95e`. The three rows were run once.

| Grid | Iterations | Seconds | Returned bound | Continuum efficiency | Max continuum sensitivity | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 256 | 10909 | 1.734 | 0.999999999001 | 0.999663142134 | 4.003110874034 | FAIL |
| 4096 | 200000 | 149.673 | 0.999998278577 | 0.999997529825 | 4.000012811050 | FAIL |
| 201 + exact support | 200000 | 35.279 | 0.999999064349 | 0.999999307462 | 4.000005453431 | NO MATCH |

The first two returned bounds exceed the continuum re-score by more than 1e-9. The two largest weights on the support-augmented grid are at the exact reference frequencies, with masses 0.416460743296 and 0.452516796738. The information scale is 0.9999999999999993 with maximum absolute residual 4.55e-13. The independent polynomial oracle passed. The separate 51-point test failed the second weight criterion (absolute deviation 0.067585976395). The focused suite took 35.61 s, above its 20 s budget.

## Architect ruling 2026-12-13

Issue comment 7668975944 distinguishes the returned grid certificate from the continuum re-score. Rows 1 and 2 are MATCH at the 1e-3 continuum efficiency tolerance. Row 3 is MATCH on efficiency and NO MATCH on weights. Its grid contains the exact continuum support, and the returned bound (0.999999064349) is below the independently re-scored efficiency (0.999999307462).

Next change to try: report candidate-grid and continuum bounds separately, and inspect slow concentration on near-support frequencies without changing the frozen benchmark.
