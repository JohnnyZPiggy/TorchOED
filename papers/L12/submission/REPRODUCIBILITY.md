# Reproducibility & Code Availability — L12 (*Physics Letters A*)

- **Public repository:** https://github.com/JohnnyZPiggy/TorchOED
- **Frozen evidence cutoff:** M6 revision commit `f3dc1329` (registry `3c7bb616`; base `ecb8040a`). No new experiments were run. `papers/L12/submission/main.tex` is the *Physics Letters A* package; `papers/L12/main.tex` is the full supplementary technical version.

## Gate Verifications, Tests, and Reports (copied from `papers/L12/README.md`)
- **C1 (classical POVM Fisher/SLD, §269):** `docs/P17_GATE.md` §269 (`3978341`, PR #1862). Tests: `tests/test_quantum_269.py::test_oracle_1_qubit_269e`, `test_oracle_2_two_qubits_269f`, `test_independent_oracles_autograd_and_lyapunov`, `test_singular_and_invalid_povm`.
- **C2 (classical noisy robust & two-stage, §270):** `docs/P17_GATE.md` §270 (`ad6804f`, PR #1880). Tests: `tests/test_quantum_robust_270.py::test_oracle_270e_robust_and_noise`, `test_noise_affine_and_tilted_dephasing`, `test_readout_monotonicity`, `test_certificate_vs_scipy_oracle`, `test_worst_case_interior_point_and_hessians`.
- **C3 (finite-shot Bayes-risk enclosure & certificate, §274):** `docs/P17_GATE.md` §274 (`6bf7306`, PR #1949; §274(g) in `f3dc1329`). Tests: `tests/test_quantum_finite_shots_274.py::test_oracle_274e_ideal`, `test_noisy_table`, `test_independent_exact_bayes_risk_n222`, `test_fbar_quadrature_and_validation`.
- **Merged CPU reports:** `reports/p17-noisy-allocation/summary.md` & `reports/p17-tomography/summary.md`.

## PDF Rebuild Commands
```bash
cd papers/L12 && latexmk -pdf main.tex
cd papers/L12/submission && latexmk -pdf main.tex
```

## Non-Machine-Certified Scope
Theorems `thm:enclosure` and `thm:cert` hold in exact arithmetic with exact $\bar{F}_s$. The implementation (`src/torchoed/quantum.py`) evaluates $\bar{F}_s$ by a 400-point weight-normalised midpoint rule in float64 without outward rounding; because underestimating $\bar{F}_s$ raises $L$, computed `lower` values and gaps are numerical approximations rather than rigorous machine enclosures.
