# P3 exact D exchange scale on CUDA

Retry outcome: **NOT_RUN**. Library `14a946afcf7262865283fdb55a00aa0dc5e96aad`, driver `e61719c0fe86b7d25bccff5ff79feaaa8cb964af`. Seed 0, case U, D criterion, k=5, n=42.

Displayed task CU 0.00, December approximately 127.69 CU. Final balance 173.77 CU. Colab runtime released: yes. Authenticated readback: 0 assignments, 0.00 CU/hr.

Controller error: ALLOCATION_FAILED.

Allocation command output:

```text
ColabRequestError: Failed to issue request POST /tun/m/assign (accelerator=L4): Service Unavailable
```

| Candidates | Path | Status | Seconds | Objective | CPU rescored | Peak GPU bytes | Peak RSS KiB |
|---:|---|---|---:|---:|---:|---:|---:|
| 100000 | cuda | NOT_RUN | — | — | — | — | — |
| 300000 | cuda | NOT_RUN | — | — | — | — | — |
| 1000000 | cuda | NOT_RUN | — | — | — | — | — |
| 100000 | cpu | NOT_RUN | — | — | — | — | — |

The retry ran CUDA first, then the CPU reference, in isolated monitored subprocesses. The earlier CPU-first attempt lost its worker before any scientific result.
No retry checkpoint was downloaded. The existing results file preserves the earlier attempt.

Next change to try: repeat the frozen CUDA-first attempt when an authorized accelerator is available.
