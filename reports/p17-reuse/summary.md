# P17 quantum OED entry reuse assessment (#1840)

## Environment and command

- **Main SHA:** `9cf0fafc88fb1a8a47aab08e6705fea44846c076`
- **Host / OS:** AMD Ryzen 7 4800H, `Windows-11-10.0.26300-SP0` (8 Torch threads)
- **Python / Torch:** Python `3.14.6`, Torch `2.15.0+cpu` (`complex128` / `float64`)
- **Command:** `.venv\Scripts\python.exe reports/p17-reuse/smoke.py`

## Reuse inventory (`main` at `9cf0fafc`)

| Capability | Existing TorchOED component / gate | Status for P17 |
|---|---|---|
| Weighted information matrices & D/A/I allocation | `torchoed.operators.information`, `torchoed.solvers.approximate.approximate_design` | **Direct reuse** when per-setting FIM is factored as rank-1 rows; needs matrix-valued setting FIM support for multi-outcome POVMs |
| D / A / E / compound optimality certificates | `torchoed.certificates.finite`, `torchoed.solvers.e_optimal.e_optimal_design` (§177, §183), `torchoed.solvers.compound.compound_design` (§257) | **Direct reuse** for classical Fisher allocation once per-setting FIMs $I_s(\theta)$ are formed |
| Bayesian / EIG sequential machinery | `torchoed.bayes` (`P2_GATE.md`, P2) | **Direct reuse** for Bayesian state-tomography EIG once Born likelihoods are supplied |
| Spectral operators | `torchoed.operators.spectral` (`P11_GATE.md`, P11) | **Partial reuse** (real symmetric eigensolvers; complex Hermitian uses native `torch.linalg.eigvalsh`) |
| Complex-tensor linear algebra & autograd | Native PyTorch `complex128` (`torch.trace`, `torch.linalg.eigvalsh`, `torch.autograd`) | **Direct reuse** (verified in `smoke.py`, zero new dependencies) |
| Density-matrix parametrisation $\rho(\theta)$ | — | **Missing** (Bloch / Cholesky / generalised Gell-Mann parametrisation + Hermitian/PSD/unit-trace checks) |
| POVM validity & Born probabilities | — | **Missing** ($E_{s,y} \succeq 0$, $\sum_y E_{s,y} = I$, $p_{s,y}(\theta) = \operatorname{Re}\operatorname{tr}(\rho(\theta) E_{s,y})$) |
| Multinomial classical FIM for general POVMs | — | **Missing** ($I_s(\theta) = \sum_y p_{s,y}^{-1} \nabla p_{s,y} \nabla p_{s,y}^\top$ with zero-probability handling) |
| Quantum Fisher information (SLD) bound | — | **Missing** (Lyapunov equation $2 \partial_j \rho = L_j \rho + \rho L_j$, $F_Q(\theta)$, $I(\xi; \theta) \preceq F_Q(\theta)$) |

## Maintained references (development references only; never dependencies)

| Reference | Version | Licence | Potential oracle role | Local check |
|---|---|---|---|---|
| QuTiP (`qutip`) | `NOT_RUN` | BSD-3-Clause | Density matrices, Bloch states, Pauli/general POVM expectation values, QFI | `NOT_RUN` (not installed/executed per scope) |
| Qiskit (`qiskit-experiments` tomography) | `NOT_RUN` | Apache-2.0 | State/process tomography circuits, Pauli & SIC-POVM measurement sets, MLE/LS reconstruction | `NOT_RUN` (not installed/executed per scope) |
| PennyLane (`pennylane`) | `NOT_RUN` | Apache-2.0 | Autodiff Born probabilities, quantum Fisher information matrix (`qml.qinfo.quantum_fisher`) | `NOT_RUN` (not installed/executed per scope) |

## Single-qubit Pauli POVM Fisher smoke (`smoke.py`)

State $\rho(r) = \frac{1}{2}(I + r \cdot \sigma)$ with $r = (0.3, -0.2, 0.5)$ and projective Pauli POVMs $E_{a,\pm} = \frac{1}{2}(I \pm \sigma_a)$ for $a \in \{X, Y, Z\}$.
State & POVM checks: $\lambda_{\min}(\rho) = 0.191779 \ge 0$, $\operatorname{tr}(\rho) = 1.000000000000000$, $\max_a \|E_{a,+} + E_{a,-} - I\|_F = 0.0$.

| Setting | $p(+)$ | $p(-)$ | Born max err | FIM max err | D-opt weight |
|---|---:|---:|---:|---:|---:|
| X | 0.650000 | 0.350000 | `0.00e+00` | `2.22e-16` | `0.33333333` |
| Y | 0.400000 | 0.600000 | `0.00e+00` | `0.00e+00` | `0.33333333` |
| Z | 0.750000 | 0.250000 | `0.00e+00` | `0.00e+00` | `0.33333333` |

`approximate_design` (D-optimal on rank-1 factors $f_a = e_a / \sqrt{1 - r_a^2}$): `value = -2.873022119561`, `efficiency_bound = 1.000000000000`, `iterations = 0`, `wall_s = 0.056`. All assertions (`Born <= 1e-15`, `FIM <= 1e-12`, weights `1/3`, `efficiency_bound >= 1 - 1e-12`) passed.

## Gaps for the `[Math]` gate (before W98 code)

- **Multinomial FIM for general POVMs:** exact formula, rank/PSD structure, and how multi-outcome setting FIMs $I_s(\theta)$ (rank $> 1$) enter approximate design solvers without rank-1 factorisation.
- **Boundary / singular states:** behaviour of $p_{s,y}^{-1} \nabla p_{s,y} \nabla p_{s,y}^\top$ when $\|r\| \to 1$ (pure states) or $p_{s,y} = 0$, and conventions for removable singularities vs singular information matrices.
- **QFI (SLD) upper bound & achievability:** exact SLD definition for mixed and pure states, Braunstein–Caves matrix inequality $I(\xi; \theta) \preceq F_Q(\theta)$, and when the scalar D/A/E gap to $F_Q$ is tight vs strictly positive (incompatible observables).
- **Allocation certificates:** equivalence-theorem directional derivatives and per-design gap certificates over a finite set of matrix-valued POVM FIMs $\{I_s(\theta)\}_{s=1}^m$ (extending §177/§183/§257 to general PSD blocks).
