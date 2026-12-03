# Criteria and efficiency bounds

Let F contain all candidate feature rows, S the chosen n distinct IDs, and M = F[S]ᵀF[S]. The information matrix must be numerically positive definite for D/A/I search.

| criterion | Maximized objective | B |
|---|---|---|
| D | logdet M | not used |
| A | −tr(M⁻¹) | identity Iₚ |
| I | −tr(M⁻¹B) | uniform candidate moment FᵀF/m |

A depends on feature scaling and coding. I measures average prediction variance over the supplied candidates. Pass `criterion="A"` or `criterion="I"` to `optimal_design`; its `objective` retains the maximization sign.

For D, G = FM⁻¹Fᵀ and the returned bound is p/(n maxⱼ Gⱼⱼ), equivalently exp(−gap/p). For A/I, Qⱼⱼ = fⱼᵀM⁻¹BM⁻¹fⱼ and the bound is tr(BM⁻¹)/(n maxⱼ Qⱼⱼ). `efficiency_lower_bound` is criterion-specific; D also retains `d_efficiency_lower_bound`.

These are conservative lower bounds against the unrestricted approximate optimum, and therefore also against the best exact or fixed-run augmented optimum. They are not achieved efficiencies. The theorems hold in exact arithmetic; float64 evaluations carry numerical error and are not interval certificates.

D/A/I use 1-/2-swap search. A local numerical certificate describes only the checked neighbourhood, never global optimality. Read the frozen [W1 definitions and proofs](https://github.com/JohnnyZPiggy/TorchOED/blob/6c9d63d3b48b5afe6a3189364e19614d9897854d/docs/W1_GENERIC_CRITERIA_GATE.md).

## Approximate designs and efficient rounding

`approximate_design` returns weights and `efficiency_bound` β, a lower bound on their efficiency relative to the approximate optimum.
`efficient_rounding` converts the weights into counts and repeated candidate IDs for n runs, with efficiency relative to the weights at least `epsilon` ε ≥ 1 − (ℓ − 1)/n, where ℓ is the support size.
The product ε·β bounds the rounded design's efficiency relative to the approximate optimum and every exact n-run design.
Both bounds are float64 evaluations, not interval certificates; see `docs/P3_GATE.md` §149–§151.

```python
import torch
from torchoed import approximate_design, efficient_rounding

x = torch.linspace(-1, 1, 101, dtype=torch.float64)
F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
r = approximate_design(F, "A")
rounded = efficient_rounding(r["weights"], 10)
assert int(rounded["counts"].sum()) == 10
assert len(rounded["ids"]) == 10
assert rounded["epsilon"] >= 1 - 3/10
assert r["efficiency_bound"] >= 1 - 1e-9
print(rounded["ids"], rounded["epsilon"],
      rounded["epsilon"] * r["efficiency_bound"])
```

## D rounding and polishing

`round_and_polish` rounds input weights and improves the resulting repeated observation events with CPU float64 D-optimal 1-swap search. The run count n must be at least the number of positive input weights. Replicates are allowed: the same candidate row may occur more than once.

```python
import torch
from torchoed import round_and_polish

F = torch.tensor([[1, -1], [1, 0], [1, 1]], dtype=torch.float64)
w = torch.full((3,), 1/3, dtype=torch.float64)
polished = round_and_polish(F, w, 6)
print(polished["counts"], polished["efficiency_bound"])
```

Here rounding gives counts [2,2,2] and determinant24; polishing gives [3,0,3] and determinant36. The squared efficiency lower bound is24/25 (bound about0.979796). It combines the input equivalence certificate, rounding loss and verified determinant improvement. This is a global efficiency lower bound, distinct from the numerical local search status in `polished["search"]`; float64 values are not interval certificates. See §155 and the [API](api.md#round-and-polish-contract-155). No runtime or speedup is claimed by this example.

## Distinct-ID D certificate

`distinct_d_efficiency_bound` evaluates a given design against the best design using the same number of distinct candidate IDs. It uses the top-n candidate leverages and can give a tighter bound than n times the maximum leverage, without running or changing an optimizer.

```python
import torch
from torchoed import distinct_d_efficiency_bound

F = torch.tensor([[2, 0], [0, 1], [1, 1], [0, 2]], dtype=torch.float64)
ids = torch.tensor([0, 1], dtype=torch.int64)
print(distinct_d_efficiency_bound(F, ids))
```

The output is8/21 (about0.380952), compared with1/4 from the maximum-leverage bound. Exhaustive distinct-pair enumeration gives achieved D efficiency1/2 in this example; neither lower bound is the achieved efficiency. This function requires distinct IDs and numerical positive definiteness. It does not certify unrestricted approximate weights or repeated observation events. Matched batches return one tensor value per batch; see §156 and the [API](api.md#distinct-id-d-efficiency-bound-156).

## Local Bernoulli logistic design

For a Bernoulli model, scale the logit's parameter Jacobian by the square root of p(1-p). The unscaled response-probability Jacobian gives a different information matrix.

```python
import torch
from torchoed import jacobian_features, approximate_design

model = torch.nn.Linear(1, 1, dtype=torch.float64).eval()
with torch.no_grad():
    model.bias.fill_(-4)
    model.weight.fill_(1.3333)
X = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
prob = model(X).detach().squeeze(-1).sigmoid()
F = jacobian_features(model, X, params=["bias", "weight"])
F = F * (prob * (1-prob)).sqrt()[:, None]
answer = approximate_design(F, "D")
print(answer["weights"], answer["efficiency_bound"])
```

This published ICAOD log3 finite-candidate example gives weights approximately [0.5,0,0.5] and a bound approximately 1. The certificate applies to the three supplied candidates, not the continuous interval [0,6]. Actual ICAOD 1.0.2 reference outputs and the shared-metric comparison are in reports/w22-local-logistic (#805); this example makes no timing claim or claim that all nonlinear models are complete.

## Two Gaussian local-design examples

These fixed-nominal examples reuse the parameter Jacobian and finite-candidate D solver. Gaussian observation variance is 1; neither example introduces a new optimizer.

```python
import torch
from torchoed import jacobian_features, approximate_design

class Emax(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    def forward(self, X):
        a, b, c = self.theta
        x = X[:, 0]
        return a + b*x/(c+x)

class ExponentialDecay(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    def forward(self, X):
        a, b = self.theta
        return a*torch.exp(-b*X[:, 0])

cases = [
    ("Emax", Emax().eval(), torch.arange(301, dtype=torch.float64)[:, None]/300),
    ("exponential", ExponentialDecay().eval(),
     torch.tensor([0., .5, 1., 1.5, 2.], dtype=torch.float64)[:, None]),
]
for name, model, X in cases:
    F = jacobian_features(model, X, params=["theta"])
    answer = approximate_design(F, "D")
    print(name, X[answer["weights"] > 1e-8].flatten(),
          answer["weights"][answer["weights"] > 1e-8],
          answer["efficiency_bound"])
```

At nominal parameters all equal to 1, Emax places weights 1/3 at x=0,1/3,1 on its 301-point grid; its normalized information determinant is 1/27648. The amplitude-exponential model places weights 1/2 at x=0,1 on its five-point grid; its determinant is exp(-2)/4. Both finite-pool D certificates are 1 in exact arithmetic. Parameter order follows each model's theta vector.

The exact development oracles and independent reviews are recorded in [Emax](https://github.com/JohnnyZPiggy/TorchOED/issues/703#issuecomment-7356141655) and [amplitude exponential](https://github.com/JohnnyZPiggy/TorchOED/issues/703#issuecomment-7356080831). These are fixed-nominal finite-pool examples, not published external comparisons, prior-optimal designs or claims that W22 acceptance is complete.

## Evaluate a selected design under prior uncertainty

A fixed design can be evaluated without implementing another optimizer. Here we reuse weights (1/2,0,1/2) on x=(1,2,3) from the accepted local logistic example above, then evaluate that selected design under a stated prior. This is an evaluation of its mean log determinant, not a claim that it is optimal for this prior.

```python
import torch
from torchoed import weighted_information, d_optimality

torch.set_num_threads(1)
x = torch.tensor([1., 2., 3.], dtype=torch.float64)
weights = x.new_tensor([.5, 0., .5])
generator = torch.Generator().manual_seed(2208)
count = 128
intercept = torch.randn((count, 1), generator=generator, dtype=torch.float64)
slope = .5 + torch.rand((count, 1), generator=generator, dtype=torch.float64)
probability = torch.sigmoid(intercept + slope*x[None, :])
basis = torch.stack((torch.ones_like(probability), x.expand_as(probability)), -1)
features = (probability*(1-probability)).sqrt()[..., None]*basis
information = weighted_information(features, weights.expand(count, -1))
per_draw = d_optimality(information)
mean_value = per_draw.mean()
mcse = per_draw.std(correction=1)/count**.5
print("selected points and weights:", x, weights)
print("independent evaluation mean logdet, MCSE:", float(mean_value), float(mcse))
```

Parameter order is (intercept,slope); the prior is a standard-normal intercept and an independent uniform slope on [0.5,1.5]. Seed2208 records the evaluation sample. The weights were selected before these draws. Under independent iid evaluation and finite second moments, MCSE squared estimates the conditional variance of the sample mean; the logistic variance envelope proves that moment condition for this fixed two-point support. MCSE is neither an efficiency certificate nor a confidence interval. Reusing optimization draws would not establish this interpretation. The same calculation can evaluate a future shared-prior design after it is selected. For A/I, use per-draw trace scores and the same sample-standard-error calculation; maximization-oriented negative scores leave MCSE unchanged.

### A and I costs on the same independent scenarios

The same selected weights and evaluation draws can also estimate A/I costs. For I, freeze each scenario's prediction moment using uniform weights over the three candidate points; do not use the selected design weights to define that moment.

```python
from torchoed import a_optimality, i_optimality

prediction_weights = torch.full_like(weights.expand(count, -1), 1/x.numel())
prediction = weighted_information(features, prediction_weights)
for label, cost in (("A", -a_optimality(information)),
                    ("I", -i_optimality(information, prediction))):
    print(label, "independent evaluation mean cost, MCSE:",
          float(cost.mean()), float(cost.std(correction=1)/count**.5))
```

These positive costs reverse the library's maximization-oriented signs; MCSE is unchanged. With this fixed two-point design, Gaussian intercept and bounded slope, both costs have finite second moments: inverse-information bounds grow at most as exp(abs(intercept)), whose square has finite Gaussian expectation. Sharing the same evaluation sample across criteria does not make it an optimization sample. These are fixed-design value estimates, not prior-optimality certificates or confidence intervals.

## Optimize one design for several frozen prior scenarios

A three-dimensional feature tensor has shape (scenario,candidate,parameter). All scenarios share candidate IDs and one probability vector; each feature row includes its model's Fisher scaling. D maximizes the mean log determinant. A/I minimize the mean inverse-trace cost,returned with the library's maximization-oriented negative sign. For I,the fixed prediction moments have shape (scenario,parameter,parameter).

```python
import torch
from torchoed import approximate_design

F_prior = torch.tensor([
    [[1., 0.], [0., 1.], [1., 1.]],
    [[2., 0.], [0., 1.], [1., 1.]],
], dtype=torch.float64)
uniform = torch.full((3,), 1 / 3, dtype=torch.float64)
B_prior = F_prior.mT @ (uniform[None, :, None] * F_prior)

for criterion in ("D", "A", "I"):
    result = approximate_design(
        F_prior, criterion,
        B=B_prior if criterion == "I" else None,
        initial_weights=uniform, prior_batch_size=1, max_iter=50,
    )
    print(criterion, result["weights"], result["value"],
          result["efficiency_bound"], result["iterations"])
```

This reuses the exact two-scenario development inputs in §158; the I moments are fixed before optimization. `prior_batch_size` controls scenario chunks for three-dimensional input; raw scenario sums/counts are combined before the candidate maximum. Existing two-dimensional local-design calls keep their behavior,and a single scenario delegates to that path. A capped result reports its actual finite-surrogate value,certificate and iteration count; do not infer convergence merely from this example's cap.

These deterministic scenarios are a frozen finite surrogate,not iid prior Monte Carlo draws. The certificate concerns its optimum. To estimate a selected design's true-prior criterion,apply the independent fixed-design evaluation recipe above to fresh iid draws under its stated moment assumptions; optimization-sample reuse does not supply that interpretation. Actual ICAOD reference and production comparisons are recorded in [the reference task](https://github.com/JohnnyZPiggy/TorchOED/issues/833) and [the production comparison](https://github.com/JohnnyZPiggy/TorchOED/issues/840),including negative or partial outcomes.

## Certify a common design in the worst scenario

`maximin_certificate` takes a three-dimensional feature tensor (scenario, candidate, parameter) and one common weight vector. It solves each scenario's local design with `approximate_design`, then returns `worst_efficiency_lower` (a lower bound on the worst scenario's standardized efficiency) and `ratio_bound` (a lower bound on the ratio to the best common maximin design over the same finite scenarios, §161 for D and §162 for A/I). It does not optimize.

```python
import torch
from torchoed import maximin_certificate

F = torch.tensor([
    [[1., 0.], [0., 1.], [2., 0.], [0., 0.]],
    [[1., 0.], [0., 1.], [0., 0.], [2., 0.]],
], dtype=torch.float64)
for w in ([.5, .5, 0., 0.], [0., .5, .25, .25]):
    result = maximin_certificate(F, F.new_tensor(w), "D")
    print(w, round(result["worst_efficiency_lower"], 6), round(result["ratio_bound"], 6))
```

The first design is locally reasonable in each scenario but certified only at one half; the second is the exact common maximin design (worst standardized efficiency 1/√2, certificate 1). Certificates concern the supplied finite scenarios and candidates only.
