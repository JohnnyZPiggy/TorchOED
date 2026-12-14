# P5 CPU mirror gap measurements

AMD Ryzen 7 4800H; 8 physical cores and torch threads; Windows-11-10.0.26300-SP0; Python 3.14.6; torch 2.15.0+cpu; main `fb82fe1d7b6b1734b64094ebdcdbba114e6973b5`.

Run `python reports/p5-cpu-gap-rows/run.py --cores 8 --cpu "AMD Ryzen 7 4800H" --main-sha fb82fe1d7b6b1734b64094ebdcdbba114e6973b5` with TorchOED importable.
RSS increase is the difference of process peaks before and after the timed call (peak working set). Three subprocesses, no warm-up; overall wall 1621.538 s.

The A rows use current main with §243. The frozen CUDA rows used a different library SHA.

| Criterion | Screen interval | Status | Seconds | Iterations | Value | Efficiency bound | RSS increase bytes |
|---|---:|---|---:|---:|---:|---:|---:|
| D | 0 | NOT_RUN (CPU cap 9 min) | — | — | — | — | — |
| A | 0 | NOT_RUN (CPU cap 9 min) | — | — | — | — | — |
| A | 10 | NOT_RUN (CPU cap 9 min) | — | — | — | — | — |

## Comparison with committed CUDA evidence

| Row | CPU value | CUDA value | Relative value delta | CPU bound | CUDA bound |
|---|---:|---:|---:|---:|---:|
| D / screen 0 | — | 0.42393321965861247 | — | — | 0.2242042580407556 |
| A / screen 0 | — | NOT_RUN | — | — | — |
| A / screen 10 | — | NOT_RUN | — | — | — |

CUDA source: [P5 screening run 3](../p5-screen-gpu-3/results.json). The D CUDA row used a Tesla T4 and took 992.35 s.
