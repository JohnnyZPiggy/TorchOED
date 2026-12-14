# P11 CPU search profiles

## Environment and protocols

AMD Ryzen 7 4800H, 8 physical cores, 8 torch intra-op threads.
Windows-11-10.0.26300-SP0; Python 3.14.6; torch 2.15.0+cpu. Memory is measured with Windows peak working set.

- Run 1, frozen main `d05791ab77845679937208e05d4ee3a4e84e43c4`: solver cap 20,000, three timed repetitions, one warm-up and one profiler repetition. Its five completed rows are preserved.
- Run 2, frozen main `fb82fe1d7b6b1734b64094ebdcdbba114e6973b5`: elapsed 1050.585 s. First-order paths use a 10-iteration warm-up, one timed call capped at 2,000 iterations, and one profiled call capped at 200 iterations. Profile shares describe the 200-iteration-cap calls.
- Exchange, maximin, sensor placement and subset selection use the original public API settings with no warm-up, one timed call and one profiled call.
- Run 2 worker wall ceiling is 150 s per path, including the compile comparisons. A shorter limit applies if the total budget is nearly exhausted.

Command for run 2 from the repository root with `PYTHONPATH=src`:

```text
python reports/p11-profile-cpu/profile.py --cores 8 --cpu "AMD Ryzen 7 4800H" --main-sha fb82fe1d7b6b1734b64094ebdcdbba114e6973b5
```

RSS increase uses the process peak after fixture construction and before profiler execution. The full operation and input-shape records are in [results.json](results.json).

## Approximate

| Run | Path | Shape | Median or single s | Min or single s | Peak RSS increase bytes | Timed iterations | Efficiency bound | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| Run 1 | approximate:D:away:10000 | [10000, 10] | 2.664541 | 2.298966 | 9818112 | 1703 | 0.999999 | MEASURED |
| Run 1 | approximate:D:pdhg:10000 | [10000, 10] | 1.041526 | 1.013052 | 12587008 | 107 | 0.9999991 | MEASURED |
| Run 1 | approximate:A:pdhg:10000 | [10000, 10] | 2.605899 | 2.513612 | 14311424 | 247 | 0.9999991 | MEASURED |
| Run 1 | approximate:D:away:100000 | [100000, 10] | 6.719808 | 6.366661 | 44281856 | 1638 | 0.999999 | MEASURED |
| Run 1 | approximate:D:pdhg:100000 | [100000, 10] | 9.10733 | 8.985457 | 69246976 | 87 | 0.9999993 | MEASURED |
| Run 2 | approximate:D:multiplicative:10000 | [10000, 10] | 1.684364 | 1.684364 | 6971392 | 2000 | 0.9999929 | MEASURED |
| Run 2 | approximate:D:mirror:10000 | [10000, 10] | 3.680793 | 3.680793 | 7467008 | 2000 | 0.6778574 | MEASURED |
| Run 2 | approximate:A:multiplicative:10000 | [10000, 10] | 2.004864 | 2.004864 | 8347648 | 2000 | 0.9998482 | MEASURED |
| Run 2 | approximate:A:away:10000 | [10000, 10] | 2.118532 | 2.118532 | 13815808 | 2000 | 0.9996241 | MEASURED |
| Run 2 | approximate:A:mirror:10000 | [10000, 10] | 4.454614 | 4.454614 | 9756672 | 2000 | 0.9171044 | MEASURED |
| Run 2 | approximate:D:multiplicative:100000 | [100000, 10] | 28.02879 | 28.02879 | 32759808 | 2000 | 0.9999909 | MEASURED |
| Run 2 | approximate:D:mirror:100000 | [100000, 10] | 31.40273 | 31.40273 | 35008512 | 2000 | 0.2606758 | MEASURED |
| Run 2 | approximate:A:multiplicative:100000 | [100000, 10] | 37.22641 | 37.22641 | 42909696 | 2000 | 0.99964 | MEASURED |
| Run 2 | approximate:A:away:100000 | [100000, 10] | 19.27579 | 19.27579 | 82903040 | 2000 | 0.9999078 | MEASURED |
| Run 2 | approximate:A:mirror:100000 | [100000, 10] | 55.30499 | 55.30499 | 43474944 | 2000 | 0.6410667 | MEASURED |
| Run 2 | approximate:A:pdhg:100000 | [100000, 10] | 26.67758 | 26.67758 | 86302720 | 287 | 0.9999992 | MEASURED |

## Exchange

| Run | Path | Shape | Median or single s | Min or single s | Peak RSS increase bytes | Timed iterations | Efficiency bound | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| Run 2 | exchange | — | — | — | — | — | — | NOT_RUN |

## Maximin

| Run | Path | Shape | Median or single s | Min or single s | Peak RSS increase bytes | Timed iterations | Efficiency bound | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| Run 2 | maximin | — | — | — | — | — | — | NOT_RUN |

## Sensor

| Run | Path | Shape | Median or single s | Min or single s | Peak RSS increase bytes | Timed iterations | Efficiency bound | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| Run 2 | sensor | — | — | — | — | — | — | NOT_RUN |

## Subset

| Run | Path | Shape | Median or single s | Min or single s | Peak RSS increase bytes | Timed iterations | Efficiency bound | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| Run 2 | subset | [100000, 32] | 26.33487 | 26.33487 | 445902848 | 500 | — | MEASURED |

## Compile comparison

Selected by the sum of Gram and sensitivity shares across both runs; approximate paths use a 2,000-iteration cap. The compiled comparison uses its own eager baseline and checks iteration count and efficiency-bound agreement.

| Path | Helper | Eager s | Compiled s | Compile setup s | Backend compile s | First call s | Status |
|---|---|---:|---:|---:|---:|---:|---|
| approximate:D:multiplicative:100000 | — | — | — | — | — | — | NOT_RUN |
| subset | selection._select_subset_v | 21.42518 | 22.31623 | 8.130924 | 0 | 26.865 | NOT_COMPARABLE |

Subset selection returned 500 iterations on both paths and exposed no efficiency bound, so the required quality comparison is NOT_COMPARABLE. The backend compile metric was zero on this host.

## Incomplete paths

- `exchange` (NOT_RUN): Worker exceeded 150.0 s wall limit
- `maximin` (NOT_RUN): Worker exceeded 150.0 s wall limit
- `sensor` (NOT_RUN): Worker exceeded 150.0 s wall limit
- `approximate:D:multiplicative:100000` (NOT_RUN):     raise exc.InvalidCxxCompiler(compiler) from e / torch._inductor.exc.InductorError: InvalidCxxCompiler: Compiler: cl is not found. /  / Set TORCHDYNAMO_VERBOSE=1 for the full Dynamo stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"

## Measured hotspots

| Run | Path | Top family | CPU self-time share | Eager s | Compiled s or status at comparison cap |
|---|---|---|---:|---:|---|
| Run 1 | approximate:D:away:10000 | other | 91.75% | 2.664541 | NOT_RUN |
| Run 1 | approximate:D:pdhg:10000 | other | 31.78% | 1.041526 | NOT_RUN |
| Run 1 | approximate:A:pdhg:10000 | other | 33.37% | 2.605899 | NOT_RUN |
| Run 1 | approximate:D:away:100000 | other | 90.17% | 6.719808 | NOT_RUN |
| Run 1 | approximate:D:pdhg:100000 | top-k | 38.21% | 9.10733 | NOT_RUN |
| Run 2 | approximate:D:multiplicative:10000 | other | 34.54% | 1.684364 | NOT_RUN |
| Run 2 | approximate:D:mirror:10000 | other | 47.62% | 3.680793 | NOT_RUN |
| Run 2 | approximate:A:multiplicative:10000 | other | 40.67% | 2.004864 | NOT_RUN |
| Run 2 | approximate:A:away:10000 | other | 70.60% | 2.118532 | NOT_RUN |
| Run 2 | approximate:A:mirror:10000 | other | 51.59% | 4.454614 | NOT_RUN |
| Run 2 | approximate:D:multiplicative:100000 | gram | 41.38% | 28.02879 | NOT_RUN |
| Run 2 | approximate:D:mirror:100000 | gram | 37.59% | 31.40273 | NOT_RUN |
| Run 2 | approximate:A:multiplicative:100000 | sensitivity reductions | 32.31% | 37.22641 | NOT_RUN |
| Run 2 | approximate:A:away:100000 | other | 72.65% | 19.27579 | NOT_RUN |
| Run 2 | approximate:A:mirror:100000 | gram | 38.80% | 55.30499 | NOT_RUN |
| Run 2 | approximate:A:pdhg:100000 | top-k | 31.68% | 26.67758 | NOT_RUN |
| Run 2 | subset | gram | 39.54% | 26.33487 | NOT_COMPARABLE |
