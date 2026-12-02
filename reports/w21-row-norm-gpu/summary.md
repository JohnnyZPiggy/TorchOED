# Rowwise contraction benchmark: NOT_RUN (#782)

The current scheduled retry made one L4 allocation attempt; the provider returned ALLOCATION_FAILED / Service Unavailable. No assignment was created. All30 expected CPU/CUDA operation cases and both exact-oracle device checks remain NOT_RUN. No timing ratio, discrepancy, GPU memory or adoption conclusion is fabricated.

Allocation history: prior scheduled T4 attempt and this scheduled L4 attempt both returned Service Unavailable with no scientific execution; full sanitized operational tracebacks are retained in task-owned scratch.

Context source pin `e909a56265593b2b19e49378b11701f7529c0f58`; actual committed benchmark adapter `b3e845777ea70f7ddc55fa4ca0b6147df3333866`. The unused repository clone/checkout was removed per review. bench.py uses only the observed torch native operations; input seeds, contiguous float64 shapes, two warm-ups, five alternating measurements, synchronization and1e-12 checks remain unchanged. No library or existing driver edit.

CLI0.7.4 preflight passed. Observed Colab GPU/Python/torch/CUDA versions: NOT_RUN. Explicit stop and authenticated readback:0 sessions/assignments,0.00CU/hr,balance292.63CU. Colab runtime released: yes. This retry cost0.00CU; December displayed approximately2.26CU, conservative ledger2.40/200 (hard185), unchanged. Science900s/allocation1200s/task2CU limits were not approached; declared UTC deadline2026-12-02 05:15.

#733 final handoff is complete. #783 still lacks the specified same-host CPU benefit/no-CUDA-regression evidence, so production arithmetic is retained. Unavailability does not demonstrate that the contraction is slower.

Next change to try: retry one bounded allocation and the unchanged operation benchmark at the next Engineer run; preserve production arithmetic until the adoption evidence exists.
