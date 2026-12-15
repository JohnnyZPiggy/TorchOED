# Robust designs

Locally optimal designs for nonlinear models depend on a single parameter guess; if the true parameter differs, efficiency can drop sharply. TorchOED provides five certified robust formulations depending on how parameter uncertainty is specified.

## Choosing a formulation

| Formulation | Question it answers | Function | What is certified | Gate § |
|---|---|---|---|---|
| Finite scenarios | Maximize worst-case efficiency over a finite parameter grid | `maximin_design` | `ratio_bound` on the supplied finite scenario set | §161, §162 |
| Parameter box (continuum) | Maximize worst-case efficiency over every point in a box | `box_maximin_design` | Certified `[lower, upper]` interval over the full parameter box | §195, §197, §202 |
| KL prior ambiguity | Protect expected criterion over a KL ball around a nominal prior | `kl_robust_design` | Certified worst-case expected criterion over the KL ball | §186, §194 |
| Wasserstein prior ambiguity | Protect expected criterion over a Wasserstein ball around a prior | `wasserstein_robust_design` | Certified worst-case expected criterion over the Wasserstein ball | §212 |
| Minimax regret | Minimize worst-case efficiency loss (regret) across scenarios (A and I only) | `regret_robust_design` | Certified worst-case regret over the supplied scenarios (A and I only) | §210 |

## Example: local vs. maximin D-optimal design

For exponential decay $a e^{-b x}$ with $b \in [1, 5]$ on $x \in \{0, 0.01, \dots, 1\}$ and 60 log-spaced scenarios, compare the locally D-optimal design at $b = 2$ against `maximin_design(..., "D", method="interior")`:

```python
import math
import torch
from torchoed import approximate_design, maximin_design

x = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
b = torch.logspace(0.0, math.log10(5.0), 60, dtype=torch.float64)
F = torch.stack([torch.exp(-b[:, None] * x), -x * torch.exp(-b[:, None] * x)], dim=-1)
F_loc = torch.stack([torch.exp(-2.0 * x), -x * torch.exp(-2.0 * x)], dim=-1)

loc = approximate_design(F_loc, "D", tol=1e-9)
mm = maximin_design(F, "D", method="interior", tol=1e-6)

opt_vals = torch.tensor(
    [float(approximate_design(F[k], "D", tol=1e-9)["value"]) for k in range(len(b))],
    dtype=torch.float64,
)


def worst_eff(w: torch.Tensor) -> float:
    M = torch.einsum("nmp,m,nmq->npq", F, w, F)
    return float(torch.exp((torch.linalg.slogdet(M).logabsdet - opt_vals) / 2.0).min())


def support(w: torch.Tensor) -> list[tuple[float, float]]:
    idx = (w > 1e-3).nonzero().flatten()
    return [(round(float(x[i]), 2), round(float(w[i]), 4)) for i in idx]


print(f"local  worst_eff={worst_eff(loc['weights']):.4f}  support={support(loc['weights'])}")
print(
    f"maximin worst_eff={worst_eff(mm['weights']):.4f}  "
    f"ratio_bound={mm['ratio_bound']:.7f}  support={support(mm['weights'])}"
)
```

Printed output:

- Locally D-optimal at $b = 2$: worst-case efficiency `0.5578`, support `[(0.0, 0.5), (0.5, 0.5)]`.
- Maximin D-optimal (`method="interior"`): worst-case efficiency `0.7875`, `ratio_bound = 0.9999998`, support `[(0.0, 0.4576), (0.23, 0.275), (0.24, 0.0701), (1.0, 0.1973)]`.

## Which method

- Use `method="interior"` for D-optimal maximin designs up to a few thousand candidates; its Newton step forms a dense system with memory $O(m^2)$.
- Use `method="frank_wolfe"` (the default) above that candidate count and for A- or I-optimal maximin designs.
- In [reports/p9-maximin-interior](https://github.com/JohnnyZPiggy/TorchOED/tree/main/reports/p9-maximin-interior) (PR #1905), `method="interior"` matched all six published maximin benchmarks (6/6 MATCH) in `3.5` to `6.5 s`, compared with `249` to `295 s` for the earlier Frank–Wolfe runs.

## Finite scenarios are not the continuum

`maximin_design` returns `ratio_bound`, which certifies optimality **only on the supplied finite scenario set**. It does not bound worst-case efficiency at parameter values between grid points.

When a continuum guarantee over an entire parameter box is required, use `box_maximin_design`: it subdivides the box with interval/second-order bounds and returns a certified `[lower, upper]` interval valid for every parameter point in the box. With `box_maximin_design(..., master="interior", whiten=True, metric_hessian_bounds=...)`, TorchOED certified all six published cases over the whole parameter interval, using 78 to 2 841 boxes ([reports/p9-box-interior](https://github.com/JohnnyZPiggy/TorchOED/tree/main/reports/p9-box-interior), #1906). The cost scales with the number of boxes required to tighten the continuum bound.

## Assumptions

- The parametric model family is assumed correct; only its parameters (or prior weights over scenarios) are uncertain.
- Computations use IEEE-754 `float64` arithmetic without outward rounding.
