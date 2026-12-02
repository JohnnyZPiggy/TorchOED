# Rowwise contraction benchmark: NOT_RUN (#782)

One T4 allocation attempt failed. No GPU assignment was created; CPU/CUDA benchmark and exact oracle checks are NOT_RUN. Thirty expected size/seed/device records explicitly remain NOT_RUN. No numerical comparison, memory estimate, timing ratio or adoption conclusion is fabricated.

Declared source `e909a56265593b2b19e49378b11701f7529c0f58`; committed adapter `ebab3e9f582443267bd6c33e3f7a10ca97c28d47`. Frozen matrices/candidate/warm-up/timing protocol are in bench.py. No library or existing driver edit. No allocation retry loop; retry on the next Engineer run.

Allocation history: the prior single T4 attempt returned Service Unavailable; its full sanitized traceback is retained in task scratch.

Controller error: ALLOCATION_FAILED. Explicit stop and authenticated usage readback succeeded:0 assignments,0.00CU/hr,balance292.63CU. No active session remained on the independent sessions readback. Observed GPU/Python/torch/CUDA runtime versions: NOT_RUN. CLI0.7.4 preflight passed.

Task0.00CU; December displayed approximately2.26CU, conservative starting ledger2.40/200CU (hard185), unchanged. Colab runtime released: yes. Deadline2026-12-02 04:20UTC; allocation1200s/science900s/task2CU bounds were not approached.

The #733 final handoff is now present, but #783 adoption still requires the missing same-host CPU/CUDA evidence. Production arithmetic is retained. This is missing evidence, not evidence that the candidate is slower.

Next change to try: retry the same bounded allocation and unchanged benchmark on the next Engineer run; preserve production arithmetic until the specified adoption evidence exists.
