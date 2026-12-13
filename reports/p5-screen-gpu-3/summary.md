# #1542 resumed A/D screening and mirror — BLOCKED

Combined checkpoint: 21 PASS-tagged rows (13 prior, 8 newly archived), 5 unfinished.
The assignment disappeared at 20:57:32 UTC. The latest final download failed. All eight preserved checkpoints were individually verified, committed and pushed before assignment loss.
NVIDIA L4, driver 580.82.07. Run 2 Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, 12 CPU threads. CLI 0.7.4.
Run 2 CU 1.01 displayed / 1.16 conservative. Task total 1.82 / 2.30 CU. December approximately 124.30 CU on the conservative ledger. Balance 176.11.
Authenticated cleanup confirmed zero sessions, zero assignments and 0.00 CU/hr.

|Comparison|Row (m, seed, criterion, method, screen, device)|Relative value delta|Same-run speedup|Agreement|
|---|---|---:|---:|---|
|screen|[1000000, 0, 'A', 'multiplicative', 10, 'cuda']|1.05899e-15|16.3806|True|
|device|[1000000, 0, 'A', 'multiplicative', 10, 'cuda']|0|—|True|
|screen|[1000000, 0, 'A', 'away', 10, 'cuda']|5.82446e-15|4.18229|True|
|device|[1000000, 0, 'A', 'away', 10, 'cuda']|1.23549e-15|—|True|
|screen|[1000000, 1, 'A', 'multiplicative', 10, 'cuda']|0|25.2236|True|
|screen|[1000000, 1, 'A', 'away', 10, 'cuda']|1.61411e-15|3.87291|True|
|screen|[1000000, 2, 'A', 'multiplicative', 10, 'cuda']|0|25.7048|True|
|screen|[1000000, 2, 'A', 'away', 10, 'cuda']|2.04833e-15|4.98346|True|
|screen|[10000000, 0, 'A', 'away', 10, 'cuda']|6.48017e-15|24.6127|True|
|device|[1000000, 0, 'D', 'multiplicative', 10, 'cuda']|1.28038e-16|0.0873366|True|
|device|[1000000, 0, 'D', 'away', 10, 'cuda']|2.56076e-16|0.138741|True|

Full row table and timing are in results.json. Cross-run observations have no same-host timing ratio.

Next change to try: review the five unfinished rows and existing per-row checkpoint evidence before an authorized follow-up.

## Final continuation attempt, 2026-12-13

Tesla T4, driver 580.82.07, Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, two CPU threads. The D mirror CUDA row at m=1,000,000 (seed 0, no screening) completed 20,000 iterations in 992.35 s. It returned value 0.42393321965861247 and efficiency bound 0.2242042580407556. PASS marks completion of the measurement. The bound is below the solver tolerance.

Checkpoint SHA-256 27196865114d646914458e953d30a2f03a09a44d46d9a8ec71cb0653bff79092, verified, committed and pushed at 08c01f6 before the per-row acknowledgment. The assignment then disappeared. Latest checkpoint contains 22 completed measurements and four NOT_RUN rows. Stop was attempted after loss. Fresh authenticated readback showed 0 sessions, 0 assignments, 0.00 CU/hr and 175.25 CU balance. This attempt used 0.42 CU displayed / 0.53 conservative. Task 2.24 / 2.83 CU, approximate December conservative total 125.34 CU.

Next change to try: resume the remaining four rows only after a ruling on assignment stability and checkpoint recovery.

## Final status

As ruled in Issue #1542 comment 7674226871, 22 measurements are retained and the four remaining rows are NOT_RUN with reason “Colab assignment lost (3 attempts, 2026-12-13)”. Those rows are D mirror CPU at 10⁶, A mirror CUDA and CPU at 10⁶, and A unscreened multiplicative CUDA at 10⁷ (seed 0). Successful L4 and T4 measurements are preserved at their original settings.

Task total 2.83 CU conservative (2.24 displayed). Next change to try: determine from the P5 exit report whether any of the four unmeasured rows is required.
