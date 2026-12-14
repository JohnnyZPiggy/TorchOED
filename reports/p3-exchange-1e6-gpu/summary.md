# P3 exact D exchange scale on CUDA

Retry outcome: **BLOCKED**. Library `14a946afcf7262865283fdb55a00aa0dc5e96aad`, driver `e61719c0fe86b7d25bccff5ff79feaaa8cb964af`. Seed 0, case U, D criterion, k=5, n=42.

Displayed task CU 0.36, December approximately 128.05 CU. Final balance 173.41 CU. Colab runtime released: yes. Authenticated readback: 0 assignments, 0.00 CU/hr. Later balance was 173.30 CU, a total displayed decrease of 0.47 CU since launch. The assignment disappeared before the explicit stop succeeded.

Tesla T4, driver 580.82.07, Python 3.13.18, Torch 2.14.1+cu130, CUDA 13.0.
Controller error: WORK_EXEC_FAILED.

| Candidates | Path | Status | Seconds | Objective | CPU rescored | Peak GPU bytes | Peak RSS KiB |
|---:|---|---|---:|---:|---:|---:|---:|
| 100000 | cuda | PASS | 172.838305501 | 59.2955345216 | 59.2955345216 | 592449536 | 1293740 |
| 300000 | cuda | PASS | 1012.76618601 | 60.106857786 | 60.106857786 | 606341632 | 1232616 |
| 1000000 | cuda | BLOCKED (last checkpoint was running) | — | — | — | — | — |
| 100000 | cpu | NOT_RUN | — | — | — | — | — |

The retry ran CUDA first, then the CPU reference, in isolated monitored subprocesses. The earlier CPU-first attempt lost its worker before any scientific result.
Downloaded result SHA-256 `848488a4a623fe67e232257329ebbf153e8fa7df2937dcfbd4ae638c0f26abfa` (3159 bytes), committed before Colab stop.

Next change to try: inspect the first incomplete row's subprocess exit and RSS before scheduling another run.
