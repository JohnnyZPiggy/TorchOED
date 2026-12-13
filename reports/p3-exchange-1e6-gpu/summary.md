# P3 exact D exchange scale on CUDA

Outcome: **BLOCKED**. Library `14a946afcf7262865283fdb55a00aa0dc5e96aad`; frozen driver `a5c71c9633c9f691fb917850c8a486fbaf829a98`. Seed 0, case U, k=5, n=42.
NVIDIA L4, driver 580.82.07; Python 3.13.18, torch 2.14.1+cu130, cuda 13.0. Controller: FAIL, WORK_EXEC_FAILED.
Task CU displayed 0.00, conservative estimate 0.16; December approximately 127.06 CU conservatively; balance 174.40 CU.
Colab runtime released: yes. Authenticated 0 assignments, 0.00 CU/hr and no sessions.

| Candidates | Path | Status | Seconds | Objective | CPU rescored | Peak GPU bytes | Notes |
|---:|---|---|---:|---:|---:|---:|---|
| 100000 | cpu | BLOCKED | — | — | — | — | worker disappeared |
| 100000 | cuda | NOT_RUN | — | — | — | — | — |
| 300000 | cpu | NOT_RUN | — | — | — | — | CPU pair out of scope |
| 300000 | cuda | NOT_RUN | — | — | — | — | — |
| 1000000 | cpu | NOT_RUN | — | — | — | — | CPU pair out of scope |
| 1000000 | cuda | NOT_RUN | — | — | — | — | — |

The controller could no longer verify the worker while the 100,000-candidate CPU row was running. The remote exit marker could not be downloaded. The [last archived snapshot](results.json) contains no completed measure or design IDs.

Downloaded result SHA-256: `5988d3120e9f1c5869d09546475cf8025ec4f25631783f0f41a68e578c6ad625` (1565 bytes), committed before stop.

Next change to try: recover the worker exit diagnostics before authorizing another frozen run.
