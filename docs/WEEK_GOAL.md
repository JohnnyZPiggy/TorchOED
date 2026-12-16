# Week 25 goal — 2026-12-17 → 2026-12-23 (P16 and P17 exits, maximin at scale)

Week 24 (CONSOLIDATION, #1291) closed on its end date. G1 met: the §1 modular layout is complete except the optional `backends/`, and the two interior-point loops share one implementation (#1926). G2 met (§183/§184; §243 merged). G3: docs batches 2–8 and the technical report (#1908) merged; batch 9 (#1899) and the report update (#1938) record the rest. Frozen held-out H66–H68 run once as-is (#1298); their verdicts are recorded in #1298 and the matrix HO cells, not here.

Baseline: `main` at the START of this goal's commit task. Week goals are the reporting frame, not a dispatch gate (Scientist, 2026-12-09/10, #548); work from any open phase continues in parallel. Roles: the Claude Architect owns architecture, dispatch, review and merges; the Engineer line (Antigravity / Codex relay) implements; the GPT Mathematician solves `[Math]` Issues only; mathematics enters a gate only after the Architect's independent verification. Next consolidation: W28.

| Goal | Falsifiable target | Actual baseline / reuse |
|---|---|---|
| **G1 P16 exit: one end-to-end causal intervention workflow with calibrated uncertainty** | The workflow of #1937 merged: cases P16-C1..C3, policies `uniform`, `observational`, `adaptive`, `oracle`, 1 000 prior-drawn replicates each, with \|z\| ≤ 4 for E[SE − posterior variance] = 0 in every case × policy cell; the unknown-noise posterior §279 (#1943) and hidden confounding with known error covariance §277 (#1933) merged with their gate oracles exact (§279 (e): E θ = 48/143, Var θ = 972/20449). | §265, §267, §268, §272, §273 merged; benchmark #1907 (`effect` does not beat `random` in squared error on C1, C3); pilot of #1937: \|z\| ≤ 1.6 with 150 replicates. |
| **G2 P17 exit: simulator-only measurement design under realistic noise and finite shots** | #1897 merged with its asserted table (26 states × 2 families × 3 noise levels, 5 policies) and the N = 3 000-shot simulation, plus §274 finite-shot Bayes-risk interval (#1914) merged with its gate oracle; `summary.md` states the gains over `uniform` without rounding them up. | §269, §270, tomography (#1867) and the interior-point worst case (#1926) merged. |
| **G3 Maximin designs at scale (P3 / P9)** | `maximin_design(F, "D", method="interior")` with an active set (#1924) succeeds at K = 200, m = 4 000, p = 2 (fails today with the element-budget error, PR #1942) and certifies a case with m = 10⁵ candidates on all candidates; A/I interior search (#1915) merged. | Interior search: published cases 6/6 MATCH in 3.5–6.5 s (#1905); m = 1 000 in 5.2 s on CPU (#1942). |

## Frozen held-out H69–H70 (frozen 2026-12-15 before the related source; Architect-computed references)

- **H69 P16 unknown noise variances, chain 1 → 2 → 3:** prior a = 4, b = 3, τ = 2 (τ² = 4); θ = w_21 w_32. Node 2 data (6 units, none targets node 2): x₁ = (1, −1, 2, 0, 1, −2), x₂ = (2, 0, 3, −1, 1, −3). Node 3 data (8 units, none targets node 3): x₂ = (2, 0, 3, −1, 1, −3, 1, 2), x₃ = (1, 1, 2, 0, −1, −2, 0, 3). Run the merged §279 node posterior and `effect_posterior` with defaults if both are merged before the run, else NOT_RUN with the reason. Exact reference: node 2 H = 45/4, m = 4/3, A = 7, B = 5, V = 2/27; node 3 H = 117/4, m = 76/117, A = 8, B = 799/117, V = 3196/95823; E θ = 304/351 = 0.86609686609686609…, Var θ = 240664/2587221 = 0.09302027155778343…. Metric: max relative error of (E θ, Var θ); MATCH iff ≤ 1e-12.
- **H70 P17 A-optimal Pauli allocation through a depolarizing channel:** one qubit, θ = (0.3, 0, 0.4) in `pauli_state`, depolarizing channel with p = 0.2 (Kraus √(1 − 3p/4) I, √(p/4) X, Y, Z; Bloch shrink η = 0.8), settings `pauli_settings(1)`, Fisher matrices by `povm_fisher`, `measurement_allocation(fishers, "A")` with defaults. Exact reference: weights ∝ √(1 − η²θ_a²), i.e. (0.33266262468653624, 0.34267811638753290, 0.32465925892593086); A* = tr M⁻¹ = (Σ_a √(1 − η²θ_a²))²/η² = 13.305992795213441675. Metric: A*/tr M(w_T)⁻¹ by dense float64 `torch.linalg.inv`; MATCH iff ≥ 1 − 1e-6. Record certificate, iterations, weight sum and nonnegativity.

The Engineer runs each once at week end, as-is; they are never tests, development or tuning inputs.

## Safeguards and boundaries

- Never put unverified mathematics into a START. All numerical claims float64 unless a row states float32 search with a float64 certificate. Core runtime torch only; R/Julia dev-only via `r-oracle.yml`; no new dependency.
- Calibration claims are Bayesian (prior-predictive), not frequentist; Chebyshev and t intervals as stated in §279 (c). Quantum results are simulator-only.
- GPU: one task in flight, ≤ 60 CU per task, monthly budget 200 CU, target ≥ 150, hard stop 185; December ≈ 144.45 CU before #1945.
- Out of scope: phase S (after P17), papers, release/tag/PyPI (Scientist action), P6 (needs the Scientist's app-store decision), Issue #13.
