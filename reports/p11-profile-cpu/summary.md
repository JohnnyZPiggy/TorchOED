# P11 CPU search profiles

## Environment

AMD Ryzen 7 4800H, 8 physical cores and 8 torch intra-op threads.
Windows-11-10.0.26300-SP0; Python 3.14.6; torch 2.15.0+cpu; main `d05791ab77845679937208e05d4ee3a4e84e43c4`.
RSS instrument: Windows peak working set. Total elapsed: 1790.470 s.

Command (from the repository root with `PYTHONPATH=src`):

```text
python reports/p11-profile-cpu/profile.py --cores 8 --cpu "AMD Ryzen 7 4800H" --main-sha d05791ab77845679937208e05d4ee3a4e84e43c4
```

Eager timing uses one warm-up and three repetitions. The separate profiler repetition reports
CPU self time by operation and input shape. RSS increase is the change in the per-process peak
working set across the unprofiled calls, after fixture construction.

## Approximate design

| Path | Shape | Median s | Minimum s | RSS increase bytes | Iterations | Efficiency bound | Status |
|---|---|---:|---:|---:|---:|---:|---|
| approximate:D:multiplicative:10000 | — | — | — | — | — | — | NOT_RUN |
| approximate:D:away:10000 | [10000, 10] | 2.66454 | 2.29897 | 9818112 | 1703 | 0.999999 | MEASURED |
| approximate:D:mirror:10000 | — | — | — | — | — | — | NOT_RUN |
| approximate:D:pdhg:10000 | [10000, 10] | 1.04153 | 1.01305 | 12587008 | 107 | 0.999999 | MEASURED |
| approximate:A:multiplicative:10000 | — | — | — | — | — | — | NOT_RUN |
| approximate:A:away:10000 | — | — | — | — | — | — | NOT_RUN |
| approximate:A:mirror:10000 | — | — | — | — | — | — | NOT_RUN |
| approximate:A:pdhg:10000 | [10000, 10] | 2.6059 | 2.51361 | 14311424 | 247 | 0.999999 | MEASURED |
| approximate:D:multiplicative:100000 | — | — | — | — | — | — | NOT_RUN |
| approximate:D:away:100000 | [100000, 10] | 6.71981 | 6.36666 | 44281856 | 1638 | 0.999999 | MEASURED |
| approximate:D:mirror:100000 | — | — | — | — | — | — | NOT_RUN |
| approximate:D:pdhg:100000 | [100000, 10] | 9.10733 | 8.98546 | 69246976 | 87 | 0.999999 | MEASURED |
| approximate:A:multiplicative:100000 | — | — | — | — | — | — | NOT_RUN |
| approximate:A:away:100000 | — | — | — | — | — | — | NOT_RUN |
| approximate:A:mirror:100000 | — | — | — | — | — | — | NOT_RUN |
| approximate:A:pdhg:100000 | — | — | — | — | — | — | NOT_RUN |

## Exchange

| Path | Shape | Median s | Minimum s | RSS increase bytes | Iterations | Efficiency bound | Status |
|---|---|---:|---:|---:|---:|---:|---|
| exchange | — | — | — | — | — | — | NOT_RUN |

## Maximin

| Path | Shape | Median s | Minimum s | RSS increase bytes | Iterations | Efficiency bound | Status |
|---|---|---:|---:|---:|---:|---:|---|
| maximin | — | — | — | — | — | — | NOT_RUN |

## Sensor

| Path | Shape | Median s | Minimum s | RSS increase bytes | Iterations | Efficiency bound | Status |
|---|---|---:|---:|---:|---:|---:|---|
| sensor | — | — | — | — | — | — | NOT_RUN |

## Subset

| Path | Shape | Median s | Minimum s | RSS increase bytes | Iterations | Efficiency bound | Status |
|---|---|---:|---:|---:|---:|---:|---|
| subset | — | — | — | — | — | — | NOT_RUN |

## Compile comparison

| Path | Helper | Compile setup s | Backend compile s | First call s | Compiled median s | Status |
|---|---|---:|---:|---:|---:|---|
| approximate:D:pdhg:100000 | — | — | — | — | — | NOT_RUN |
| approximate:D:pdhg:10000 | — | — | — | — | — | NOT_RUN |

## Incomplete measurements

- `approximate:D:multiplicative:10000` (NOT_RUN): 180.0 s worker budget
- `approximate:D:mirror:10000` (NOT_RUN): 180.0 s worker budget
- `approximate:A:multiplicative:10000` (NOT_RUN): 180.0 s worker budget
- `approximate:A:away:10000` (NOT_RUN): 180.0 s worker budget
- `approximate:A:mirror:10000` (NOT_RUN): 180.0 s worker budget
- `approximate:D:multiplicative:100000` (NOT_RUN): 180.0 s worker budget
- `approximate:D:mirror:100000` (NOT_RUN): 180.0 s worker budget
- `approximate:A:multiplicative:100000` (NOT_RUN): 180.0 s worker budget
- `approximate:A:away:100000` (NOT_RUN): 17.8 s worker budget
- `approximate:A:mirror:100000` (NOT_RUN): 30 minute total budget
- `approximate:A:pdhg:100000` (NOT_RUN): 30 minute total budget
- `exchange` (NOT_RUN): 30 minute total budget
- `maximin` (NOT_RUN): 30 minute total budget
- `sensor` (NOT_RUN): 30 minute total budget
- `subset` (NOT_RUN): 30 minute total budget
- `approximate:D:pdhg:100000` (NOT_RUN): 30 minute total budget
- `approximate:D:pdhg:10000` (NOT_RUN): 30 minute total budget

## Measured hotspots

The [complete data](results.json) includes top operations by CPU self time and all family shares.

| Path | Top family | Share of CPU self time | Eager median s | Compiled median s or status |
|---|---|---:|---:|---|
| approximate:D:away:10000 | other | 91.75% | 2.66454 | NOT_RUN |
| approximate:D:pdhg:10000 | other | 31.78% | 1.04153 | NOT_RUN |
| approximate:A:pdhg:10000 | other | 33.37% | 2.6059 | NOT_RUN |
| approximate:D:away:100000 | other | 90.17% | 6.71981 | NOT_RUN |
| approximate:D:pdhg:100000 | top-k | 38.21% | 9.10733 | NOT_RUN |
