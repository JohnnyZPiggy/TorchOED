# W21 triangular-solve completion (#710): NOT_RUN

Library pin `96a242ef506a6fb58b47dd20ddcda06ada56ca5c`; exact driver `5b59ab55cdb26cd6a762f61100f5dd692e397aea`. The only driver edit is its sha= line. Frozen cell list and all numerical operations unchanged; no #708 rows reused. All 44 calls are NOT_RUN, including the warm-up. No GPU model or remote versions, timing, kernel counts, CPU/CUDA or scaling ratios were measured in this task.

Pinned controller local preflight PASS. H100, A100 and L4 returned ALLOCATION_FAILED; each attempt was followed by an explicit stop and an authenticated zero-assignment readback. Before any T4 allocation command, authenticated usage failed and the controller stopped with READBACK_UNVERIFIED. A separate inventory request returned `ReadTimeout: HTTPSConnectionPool(host='colab.research.google.com', port=443): Read timed out. (read timeout=120)`. These are access/transport failures, not a numerical failure. No retry loop; other lanes continued independently.

A later bounded authenticated readback recovered: balance 294.68 CU, 0 active assignments, 0.00 CU/hr. Colab runtime released: yes (none from this task remained). Task displayed CU delta 0.00, December displayed total approximately 0.21 CU; 0.01-CU precision and billing lag apply. CLI 0.7.4. Allocation budget 3600 s including cleanup; science 3000 s; per-call 300 s; task ceiling 2 CU. The conservative 18:20 UTC deadline was not reached.

The six evidence files preserve all controller attempts and the complete NOT_RUN cell list. `rescore.py` is copied unchanged from #705: 0 PASS / 0 FAIL because no numerical rows exist; this is NOT_RUN validation, not a scientific pass. All required per-device/form timing tables, t(10^6)/t(10^5), CUDA/CPU ratios, and kernel counts are NOT_RUN. The full Definition of Done is unmet. Final-SHA CI is recorded in the PR handoff.

next change to try: retry the unchanged frozen protocol in the next authorized GPU run after Colab access is healthy; fastest CUDA form at m=10^6 remains NOT_RUN.
