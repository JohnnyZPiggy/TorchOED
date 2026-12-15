# Intervention selection

TorchOED implements interventional covariance evaluation and certified continuous intervention allocation for linear-Gaussian structural causal models (SCMs) in `torchoed.causal`.

## Model and assumptions

- **Linear-Gaussian SCM** $X = B X + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, \operatorname{diag}(\sigma^2))$ on a **known DAG** (§265, §268) or a **finite family of known candidate DAGs** (§267).
- **No hidden confounders** (causal sufficiency) and **known noise variances** $\sigma_j^2 > 0$.
- **Hard interventions** $\operatorname{do}(X_T \sim \mathcal{N}(0, s^2 I))$ zero incoming edges to targets $T$ and replace their noise variances by $s^2$.

## Functions (`torchoed.causal`)

| Function | Question | Certificate | Gate |
|---|---|---|---|
| `scm_covariances(B, targets, sigma, s=1.0)` | Interventional covariances $\Sigma_T$ | Exact float64 linear algebra | §265, §267 |
| `scm_parent_covariances(B, parents, targets, sigma, s=1.0)` | Parent-vector moments $C_{jT}$ | Exact float64 slices | §265 |
| `intervention_allocation(moments, targets, n, sigma, tau=1.0, ...)` | Allocate interventions to learn edge weights | Duality gap on continuous Jensen surrogate $U_2(\xi)$ | §265 |
| `graph_information_bounds(covs, prior, counts, *, alpha=0.5)` | Bound $I(G; D)$ for a given count vector | Pairwise Chernoff lower $L_\alpha$ and KL upper $U$ bounds | §267 |
| `graph_allocation(covs, prior, n, ...)` | Allocate interventions to identify the DAG | Duality gap on continuous Bhattacharyya lower bound $L(\xi)$ | §267 |
| `total_effect_gradient(B, parents, source, target)` | Total effect $\theta$ and edge-weight gradient | Exact float64 inverse and derivative | §268 |
| `effect_allocation(moments, targets, n, sigma, Q, tau=1.0, ...)` | Allocate interventions to estimate a target effect | Duality gap on continuous surrogate variance $v(\xi)$ | §268 |

## Example (§267 (c) two-node family)

Two graphs $G_1: 1 \to 2$ ($b=1$, $\sigma=(1,1)$) and $G_2: 2 \to 1$ ($b=1/2$, $\sigma=(1/\sqrt{2}, \sqrt{2})$) share the exact same observational covariance $\begin{pmatrix}1 & 1\\ 1 & 2\end{pmatrix}$ alongside the empty graph $G_0$. Observation alone cannot separate $G_1$ from $G_2$; intervening on node 1 or node 2 breaks the equivalence:

```python
import math
import torch
from torchoed.causal import graph_allocation, graph_information_bounds, scm_covariances

targets = [(), (0,), (1,)]
s = 1.0
B0 = torch.zeros((2, 2), dtype=torch.float64)
B1 = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
B2 = torch.tensor([[0.0, 0.5], [0.0, 0.0]], dtype=torch.float64)
sig01 = torch.tensor([1.0, 1.0], dtype=torch.float64)
sig2 = torch.tensor([1.0 / math.sqrt(2.0), math.sqrt(2.0)], dtype=torch.float64)
covs = [
    scm_covariances(B0, targets, sig01, s=s),
    scm_covariances(B1, targets, sig01, s=s),
    scm_covariances(B2, targets, sig2, s=s),
]
prior = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
obs = graph_information_bounds(covs, prior, torch.tensor([20.0, 0.0, 0.0], dtype=torch.float64))
print(f"Obs only (n=20): L={float(obs['lower']):.6f}, U={float(obs['upper']):.6f}, KL(G1,G2)={float(obs['kl'][1, 2]):.6f}")
opt = graph_allocation(covs, prior, n=20.0, tol=1e-10)
print(f"Certified allocation: weights={[round(x, 4) for x in opt['weights'].tolist()]}, L={opt['lower']:.6f}, U={opt['upper']:.6f}, gap={opt['gap']:.2e}")
```

## What is certified and what is not

- **Certified:** optimality of the **continuous** weight vector $\xi \in \Delta$ for the convex **surrogate** objective ($U_2$ in §265, $L(\xi)$ in §267, $v(\xi)$ in §268), in float64 without outward rounding.
- **Not certified:** exact mutual information $I(w; D)$ or $I(G; D)$, or the exact posterior variance of a nonlinear path-product effect. Integer sample-count allocations with a certified rounding loss are available in `torchoed.causal_budget.budgeted_allocation` (§273, #1927), where the certified loss refers to the surrogate objective rather than to exact information.
- **Unidentifiable candidates:** two candidate graphs $G_k, G_l$ with identical interventional covariances $\Sigma_T(G_k) = \Sigma_T(G_l)$ across every allowed target $T \in \mathcal{T}$ have zero pairwise KL and Chernoff divergence and **no intervention in $\mathcal{T}$ can separate them** (for instance, Markov-equivalent graphs under observation-only $\mathcal{T} = \{\emptyset\}$).
