# Training-data selection

TorchOED provides certified subset selection over a feature matrix $X \in \mathbb{R}^{m \times d}$ in `torchoed.selection` (`select_subset` is also re-exported from `torchoed`).

## Objectives

- **Logdet (`logdet` / D):** $\Psi(S) = \log\det\!\left(I + \frac{1}{\lambda} X_S^\top X_S\right)$, a monotone submodular function that rewards feature-space volume.
- **V-optimal (`V`):** $\Phi_V(S) = \operatorname{tr}\!\left(B (\lambda I + X_S^\top X_S)^{-1}\right)$ for a target second-moment matrix $B$ (such as $X_{\text{pool}}^\top X_{\text{pool}} / m$), minimizing average prediction variance on $B$.

## Selectors (`torchoed.selection`)

| Selector | Constraint / mode | Certificate returned | Gate |
|---|---|---|---|
| `select_subset(X, k, *, criterion="D", ridge=1.0, target=None, ...)` | Cardinality $k$ (logdet `D` or `V`-optimal, greedy + 1-swap) | Frank–Wolfe continuous relaxation bound (`upper` for D, `lower` for V) and `gap` | §219 |
| `select_subset_budget(X, costs, budget, *, ridge=1.0, relax_iter=500)` | Linear cost / token budget $\sum_{i \in S} c_i \le C$ (logdet) | Fractional-knapsack Frank–Wolfe `upper` bound and `gap` | §258 |
| `select_subset_groups(X, k, groups, quotas, *, ridge=1.0, relax_iter=200)` | Cardinality $k$ with disjoint group quotas (logdet) | Minimum of a-posteriori matroid prefix bound and Frank–Wolfe `upper` bound | §259 |
| `select_subset_greedy(X, k, *, ridge=1.0, method="lazy", eta=0.1, groups=None, quotas=None, ...)` | Cardinality $k$ (or group quotas) via `plain`, `lazy`, or `stochastic` greedy | A-posteriori submodular `upper` bound (plus deterministic/expectation guarantee) | §263 |

## Example

Selecting a token-budgeted subset on synthetic features and inspecting the certified upper bound and gap:

```python
import torch
from torchoed.selection import select_subset_budget

g = torch.Generator().manual_seed(0)
X = torch.randn(200, 16, generator=g, dtype=torch.float64)
costs = torch.randint(5, 25, (200,), generator=g).to(torch.float64)

res = select_subset_budget(X, costs, budget=300.0, ridge=1.0, relax_iter=300)
print(
    f"|S| = {len(res['subset'])}, cost = {float(res['cost']):.1f}, "
    f"Psi = {float(res['value']):.4f}, upper = {float(res['upper']):.4f}, "
    f"gap = {float(res['gap']):.4f}"
)
```

## What the certificate does not tell you

A tight `gap` certifies that the selected subset is near-optimal for $\Psi(S)$ or $\Phi_V(S)$ on the supplied feature matrix $X$. **It does not certify downstream predictive accuracy.** On the frozen BANKING77 / SmolLM2-135M linear-probe benchmark (protocol v2), every information criterion tested lost to uniform random selection at both $k = 500$ and $k = 2000$:

- **Random won on held-out accuracy:** `random` reached `0.4985 ± 0.0163` ($k=500$) and `0.7258 ± 0.0058` ($k=2000$), ahead of `logdet` (`0.1679` / `0.5240`, [p14-w87-v2](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p14-w87-v2/summary.md)), `logdet_budget` (`0.3877` / `0.6172` vs `random_budget` `0.4956` / `0.7251`, [p14-w87-cost](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p14-w87-cost/summary.md)), `logdet_groups` (`0.3831` / `0.6663`, [p14-w87-groups](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p14-w87-groups/summary.md)), and `v_opt` (`0.2802` / `0.6036`, [p14-w87-v](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p14-w87-v/summary.md)).
- **High-norm rows are over-selected:** `logdet` and `v_opt` picked rows with `3.71×` and `2.97×` the pool mean $\|x\|^2$ at $k = 500$ (`2.61×` and `2.31×` at $k = 2000$), while `random` stayed near `1.0×` ([p14-w87-v](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p14-w87-v/summary.md)).
- **Lazy greedy saves evaluations, not wall time on dense data:** on synthetic $m = 10^6, d = 64$, `method="lazy"` matched `plain` with `24.2×` fewer marginal evaluations (`4.13M` vs `100.0M`) but took `17.08 s` vs `9.58 s` for `plain` because gathering non-contiguous rows is slower than contiguous rank-1 updates ([p14-w86-scale](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p14-w86-scale/summary.md)).
- **Sketch bounds are void below rank:** on the rank-576 BANKING77 pool, Gaussian sketches of dimension $r \in \{16, 64, 128\}$ gave distortion $\varepsilon \in [8.82, 46.13] \ge 1$, making all §258 (f) bounds void while underestimating $\Psi(S)$ by `31.9%`–`94.4%` ([p14-w86-scale](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p14-w86-scale/summary.md)).

**Practical advice:** always evaluate any selected subset against a uniform random subset of the same size (or matched budget) on your actual downstream validation metric.
