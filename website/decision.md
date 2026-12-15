# Decision-focused design

TorchOED implements expected value of sample information (EVSI) and distributionally robust EVSI in `torchoed.criteria.decision` (`evsi` and `gaussian_evsi` are also re-exported from `torchoed`).

## EVSI vs EIG

- **Expected information gain (EIG)** measures reduction in parameter entropy (in nats), weighting all parameter directions equally regardless of how parameters affect a downstream decision.
- **Expected value of sample information (EVSI)** measures the expected gain in downstream decision utility from observing an experiment's outcome before choosing an action $a \in \{1, \dots, J\}$, minus any experiment cost $c$. An experiment with lower EIG can have higher net EVSI when it resolves decision-relevant uncertainty cheaply.

## Functions (`torchoed.criteria.decision`)

| Function | Inputs | Exact / bounded / estimate | Gate |
|---|---|---|---|
| `evsi(prior, likelihood, utility, *, cost=0.0, repeats=1)` | Finite prior $\pi$, likelihood $P(\cdot \mid \theta)$, utility $U_{a,\theta}$, cost, i.i.d. repeats | **Exact** gross/net EVSI, EVPI, and Bayes regret (float64) | §254 |
| `gaussian_evsi(design, prior_mean, prior_cov, noise_std, alpha, beta, *, cost=0.0, tau=None, samples=0, generator=None)` | Linear-Gaussian design $X$, prior $(\mu, \Sigma)$, noise $\sigma$, linear utilities $\alpha_a + \beta_a^\top \theta$ | **Exact** for $J=2$ ($\tau=\text{None}$); **MC estimate** with SE (and smooth bias bound $\tau\log J$ when $\tau>0$) for $J>2$ | §256 |
| `worst_case_risk(risk, prior, *, ambiguity, radius)` | Per-state risk vector, nominal prior, TV or KL ball radius | **Exact** worst-case risk and attaining prior (float64) | §261 |
| `robust_evsi(prior, likelihood, utility, *, ambiguity, radius, tol=1e-8, max_iter=20_000)` | Finite prior, likelihood(s), utility, TV or KL ball radius | **Valid bracket** `[gross_lower, gross_upper]` on robust Bayes risk without data minus robust Bayes risk with data, each with its own worst prior in the ball (float64) | §261 |

## Example

The §254 (f) two-state problem ($\pi = (3/5, 2/5)$, $P(y=1\mid\theta)=(1/5, 9/10)$, $U = I_2$) has exact gross EVSI $6/25 = 0.24$, followed by `robust_evsi` under a total-variation ball of radius `0.1`:

```python
import torch
from torchoed import evsi
from torchoed.criteria.decision import robust_evsi

prior = torch.tensor([0.6, 0.4], dtype=torch.float64)
lik = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
utility = torch.eye(2, dtype=torch.float64)

nom = evsi(prior, lik, utility, cost=0.05)
print(f"EVPI = {float(nom['evpi']):.6f}, gross EVSI = {float(nom['gross'][0]):.6f}, net = {float(nom['net'][0]):.6f}")

rob = robust_evsi(prior, lik, utility, ambiguity="tv", radius=0.1)
lo, hi = float(rob["gross_lower"][0]), float(rob["gross_upper"][0])
print(f"TV(0.1) robust gross EVSI bracket = [{lo:.6f}, {hi:.6f}] (width = {hi - lo:.6f}, iters = {int(rob['iterations'][0])})")
```

## Reading a robust bracket

`robust_evsi` returns a valid lower and upper bound `[gross_lower, gross_upper]` on the robust Bayes risk without data minus the robust Bayes risk with data, each evaluated at its own worst prior in the ambiguity ball (§261). TV balls are solved by a linear program and normally yield tight brackets in a few iterations; KL balls are solved by an interior-point search, also tight in a few iterations. If either search stops early, mirror descent continues from the valid bracket, and a wide bracket can remain. Compare two designs only when their brackets are **disjoint** (one design's `gross_lower` exceeds the other's `gross_upper`). If a bracket is wide — or if `gross_lower` is negative, which only reflects solver looseness since the robust value is nonnegative — do not claim a ranking; increase `max_iter`, tighten `tol`, or note that the experiments are not separated at the current tolerance.

## Assumptions and scope

- `evsi`, `worst_case_risk`, and `robust_evsi` assume a **finite** state space, finite action set, finite observation support, and a **known likelihood** $P(y \mid \theta)$; ambiguity in `robust_evsi` covers the prior only.
- `gaussian_evsi` assumes a linear-Gaussian observation model with known noise variance and **linear** utilities in $\theta$.
- All exact values and brackets are computed in IEEE-754 float64, not outward-rounded interval enclosures. See [reports/p13-decision-example/summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p13-decision-example/summary.md) and [reports/p13-pricing/summary.md](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p13-pricing/summary.md).
