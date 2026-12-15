# P3 exact D exchange scale on CUDA

Retry outcome (2026-12-15): **BLOCKED — assignment loss (not host OOM, not GPU OOM)**. Library `14a946afcf7262865283fdb55a00aa0dc5e96aad`, frozen retry driver `e681ff79f2296238cadf66713e549595d051fd78`. Seed 0, case U, D criterion, k=5, n=42.

- **Allocation:** L4 returned `HTTP 503 Service Unavailable`; fallback allocated `Tesla T4` High-RAM (`gpu-t4-hm-use1c0-1875yn29kmw6e`, `2.17 CU/hr`), driver `580.82.07`, Python `3.13.18`, Torch `2.14.1+cu130`, CUDA `13.0`, 8 Xeon vCPUs, 51.0 GiB host RAM.
- **CU & cleanup:** Retry used **0.66 CU** (`158.57 → 157.91 CU`, budget `<= 20 CU`). Cumulative December CU ≈ `143.44 CU` (hard stop `185 CU`). Final readback: `0` active assignments, `0.00 CU/hr`, `[colab] No active sessions found on server.`
- **Attribution (60 s telemetry):** 22 consecutive 60 s samples were downloaded to persistent WSL `~/sae-runs/1634/telemetry.jsonl` (SHA-256 `f426f35353180d4dfc13256aca08c60aad8f54aec7f03111e0e63501333db1d2`, 8899 bytes). The last sample before the assignment disappeared was at `2026-12-15T07:56:56Z` (`elapsed_s = 1260.77 s`, ~21 min after launch):
  - subprocess `pid = 530`, `status = "running"`, `exit_code = null` (never exited or OOM-killed),
  - host RSS flat at `1,423,132 KiB` (~1.36 GiB) with `50,422,244 KiB` (~48.1 GiB) host `MemAvailable`,
  - GPU VRAM flat at `1,363 / 15,360 MiB` (8.9%) with `24%` GPU utilization.
  - Because `bench.py` was launched detached (`start_new_session=True`), the Colab Jupyter kernel stayed `Status: IDLE`, matching Colab's ~20 min idle/preemption reclamation.
- **Custody:** Downloaded `results.json` SHA-256 `a5b3349ff873b1111d354d86230991a0d5e8b461db82f7825f5cb73d5fef56f2` (3995 bytes), verified and committed before cleanup confirmation.

| Candidates | Path | Status | Seconds | Objective | CPU rescored | Peak GPU bytes | Peak RSS KiB |
|---:|---|---|---:|---:|---:|---:|---:|
| 100000 | cuda | PASS (accepted 2026-12-14 T4 run) | 172.838305501 | 59.2955345216 | 59.2955345216 | 592449536 | 1293740 |
| 300000 | cuda | PASS (accepted 2026-12-14 T4 run) | 1012.76618601 | 60.106857786 | 60.106857786 | 606341632 | 1232616 |
| 1000000 | cuda | BLOCKED (assignment lost at ~1261 s; `exit_code=null`, RSS 1.36 GiB / 51 GiB, VRAM 1.36 / 15.36 GiB) | — | — | — | — | 1423132 |
| 100000 | cpu | NOT_RUN (stopped after 10^6 assignment loss) | — | — | — | — | — |

Per the 2026-12-14 Architect ruling, stopping here with no third attempt without a new ruling.

Next change to try: run the 10^6 row with an active foreground Jupyter kernel (avoiding `Status: IDLE` reclamation) or on L4 when available, since host RAM (1.36 / 51.0 GiB) and GPU VRAM (1.36 / 15.36 GiB) are flat and not near OOM.
