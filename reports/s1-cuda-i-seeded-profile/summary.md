# Pre-registered Predictions — S1-M2 CUDA Maximin I: Seeded Rounds + §332 + Profile (#2347)

- **P1:** CUDA wall `f2d098ee` / `80afc352` ≤ 0.8.
- **P2:** `reason == "certified"` on all three and `ratio_bound_certified` within 1e-6 of each other.
- **P3:** CUDA wall `main` / `f2d098ee` ≤ 1.05.
- **P4:** in the profiled run, one op name or one wrapped function accounts for ≥ 30 % of the time outside `_maximin_locals`.
