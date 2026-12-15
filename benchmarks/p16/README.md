# P16 W95 Frozen Causal OED Benchmarks (`P16-C1` … `P16-C6`)

**Frozen:** `2026-12-15` (before selection code #1824 §265 and #1837 §267 is merged; never tuned against).

## Cases

| ID | `q` | SCM | Seed | Budget `n` | Held-out |
|---|---:|---|---:|---:|---|
| `P16-C1` | 5 | linear-Gaussian | 1601 | 50 | No |
| `P16-C2` | 5 | linear-Gaussian | 1602 | 200 | No |
| `P16-C3` | 8 | linear-Gaussian | 1603 | 100 | No |
| `P16-C4` | 12 | linear-Gaussian | 1604 | 200 | **Yes** |
| `P16-C5` | 5 | nonlinear additive (`X_j = Σ_k w_jk tanh(X_k) + ε_j`) | 1605 | 100 | No |
| `P16-C6` | 8 | nonlinear additive (`X_j = Σ_k w_jk tanh(X_k) + ε_j`) | 1606 | 200 | **Yes** |

- **True DAG & parameters:** random topological order (`randperm`), forward Erdős–Rényi edges with probability `2 / (q - 1)`, edge weights `w_jk = ±U(0.5, 1.5)`, noise std `σ_j = U(0.5, 1.5)` (float64, CPU, `torch.Generator().manual_seed(seed)`).
- **Intervention menu:** `𝒯 = {∅} ∪ {{j} : j = 0..q-1}`, hard `do(X_j = u)` with `u ~ N(0, 1)`.
- **Candidate family (`K = 8`, uniform prior):** true DAG plus 7 distinct single-edge acyclic perturbations (reverse, delete, or add). Linear cases fit each candidate's `(B, σ)` from the true observational covariance in topological order and record `observationally_equivalent`; nonlinear cases store graphs only.
- **Evaluation effect pair `(i, j)`:** directed path `i ⇝ j` of maximal length (ties: smallest `i`, then `j`), with true total effect `((I - B)⁻¹)_{j, i}` for linear cases (`null` for nonlinear).
- **Held-out discipline:** `P16-C4` and `P16-C6` are held-out and evaluated once per week, as-is.

## Fixed evaluation metrics & baselines (not computed here)

- **Graph recovery:** posterior mass on the candidates with `interventionally_identical = true`, and SHD as the smallest SHD to the truth within the highest-mass class of identical candidates (candidates that add a zero-weight edge from a non-descendant induce the same distribution under every intervention in the menu, so no design can separate them from the truth).
- **Effect estimation (linear cases):** squared error of the posterior-mean total effect for `(i, j)`.
- **Utility:** log of the posterior mass on the candidates with `interventionally_identical = true`.
- **Baselines at matched `n`:** observational only, uniform random single-node interventions, §265 parameter allocation, §267 graph allocation.
- **Data simulation seeds:** `0, 1, 2, 3, 4` (fixed).

## Verification

```bash
python benchmarks/p16/cases.py --check
```
