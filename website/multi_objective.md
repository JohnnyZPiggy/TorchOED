# Multi-objective designs

TorchOED solves continuous multi-objective optimal experimental design problems over a finite candidate matrix `F` (float64) and returns per-design and front-level duality certificates. All seven functions live in `torchoed.solvers.compound`.

## Objectives and normalization

Every criterion is placed on a common concave log-efficiency scale so that a weighted sum trades off relative efficiencies rather than raw matrix scales:

- **D-optimality:** $\ell_D(M) = \frac{1}{p}\log\det M$
- **A-optimality:** $\ell_A(M) = -\log\operatorname{tr}(M^{-1})$
- **I-optimality:** $\ell_I(M) = -\log\operatorname{tr}(W M^{-1})$ for a positive semidefinite weighting matrix $W$
- **E-optimality:** $\ell_E(M) = \log\lambda_{\min}(M)$

On this scale, an additive difference of `0.01` corresponds to an efficiency ratio of $\exp(-0.01) \approx 0.99005$ (about a 1% loss in relative efficiency).

For multi-scenario robust fronts (§264), each scenario $s$ is first normalized by its own optimum $\ell_{D,s}^*$ and $\ell_{A,s}^*$ so that $\psi_D(\xi) = \min_s (\ell_D(M_s(\xi)) - \ell_{D,s}^*)$ and $\psi_A(\xi) = \min_s (\ell_A(M_s(\xi)) - \ell_{A,s}^*)$ both lie in $(-\infty, 0]$ and compare worst-case log-efficiencies across scenarios on the same scale.

## Functions (`torchoed.solvers.compound`)

| Function & signature | Question it answers | Certificate returned | Gate |
|---|---|---|---|
| `compound_design(F, weights, *, W=None, init=None, tol=1e-10, max_iter=20_000)` | Maximize $\lambda_D \ell_D + \lambda_A \ell_A + \lambda_I \ell_I$ | Per-design duality `gap` | §257 |
| `epsilon_constraint_design(F, epsilon, *, tol=1e-10, max_iter=20_000, bisection=60)` | Maximize D-efficiency subject to A-efficiency $\ge \varepsilon$ | Per-design dual `gap` and multiplier `mu` | §257 |
| `front_bound(objectives, lambdas, gaps)` | Certify a 2-objective weighted front against all feasible designs | Directed additive tolerance `delta` and next `lambda_next` | §260 |
| `cost_constrained_d_design(F, costs, budget, *, tol=1e-10, max_iter=20_000)` | Maximize $\ell_D(M(\xi))$ subject to $c^\top \xi \le B$ | Dual `gap` and cost multiplier `nu` | §260 |
| `cost_front_bound(budgets, values, slopes, certificates)` | Certify the cost–information curve across budgets | Sandwich `gap` ($U - L_0$) and `next_budget` | §262 |
| `robust_compound_design(F, v, lam, *, references=None, tol=1e-8, max_iter=20_000)` | Maximize $\lambda \psi_D(\xi) + (1-\lambda)\psi_A(\xi)$ across scenarios | Scenario-weighted `gap` and dual scenario weights | §264 |
| `compound_e_design(F, weights, *, eps=None, init=None, tol=1e-8, max_iter=20_000, q_steps=50)` | Maximize weighted D/A/E objective | Per-design subgradient `gap` (valid at every iterate) | §266 |

## Example

```python
import torch
from torchoed.solvers.compound import (
    compound_design,
    cost_constrained_d_design,
    front_bound,
)

x = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
F = torch.stack([torch.ones_like(x), x, x * x], dim=1)

lambdas = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
sols = [compound_design(F, (float(lam), 1.0 - float(lam), 0.0), tol=1e-10) for lam in lambdas]
objs = torch.stack([s["objectives"][:2] for s in sols])
gaps = torch.tensor([s["gap"] for s in sols], dtype=torch.float64)
fb = front_bound(objs, lambdas, gaps)
print(f"3-point D-A front delta = {fb['delta']:.6e}")

costs = 1.0 + x * x
cc = cost_constrained_d_design(F, costs, budget=1.5, tol=1e-10)
print(f"cost-constrained D: cost={cc['cost']:.6f}, log_d={cc['objective']:.6f}, gap={cc['gap']:.2e}")
```

## Limitations

- **Supported points only:** weighted sums (`compound_design`, `robust_compound_design`, `compound_e_design`) recover only supported points of the convex Pareto front.
- **Continuous relaxation, not integer designs:** all certificates hold over continuous probability weights on the supplied candidate grid, not exact $n$-run integer designs; see the exhaustive $n = 8$ enumeration in [reports/p15-industrial/summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p15-industrial/summary.md) (largest directed distance `0.079432` below the certified outer set).
- **Weakly Pareto endpoints:** solutions at extreme weights ($\lambda = 0$ or $\lambda = 1$) can be weakly Pareto when the primary optimum is not unique.
- **Float64 certificates:** reported duality gaps and front tolerances are evaluated in IEEE-754 float64 and are not outward-rounded interval enclosures.
- **`compound_e_design` convergence:** no convergence rate is claimed; the damped multiplicative step can stall when $\lambda_{\min}(M)$ has multiplicity $> 1$, in which case the reported gap remains large and remains a valid upper bound on suboptimality.

## Reports

- [reports/p15-front/summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p15-front/summary.md) — adaptive D–A front ($\delta = 9.858 \times 10^{-4}$), $n = 9$ integer oracle, and adaptive cost–information front (gap $8.4391 \times 10^{-3}$).
- [reports/p15-industrial/summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p15-industrial/summary.md) — industrial $3^2$ RSM D–I front ($\delta = 8.425 \times 10^{-4}$) and exhaustive $n = 8$ integer enumeration.
- [reports/p15-robust/summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p15-robust/summary.md) — robust maximin D–A front ($\delta = 0.007717$ in 5 solves).
- [reports/p15-de-front/summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p15-de-front/summary.md) — adaptive D–E front ($\delta = 9.665 \times 10^{-4}$ in 20 solves).
