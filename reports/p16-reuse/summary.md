# P16 causal OED entry reuse and literature assessment (#1872)

## Environment and command

- **Base SHA:** `121fbe5` (`main`) · **Host / OS:** AMD Ryzen 7 4800H, Windows 11 · **Python / Torch:** `3.14.6` / `2.15.0+cpu` (`float64`)
- **Command:** `.venv\Scripts\python.exe reports/p16-reuse/smoke.py` (< 1 s)

## 1. Reuse inventory

| Capability | Existing TorchOED module | Status for P16 |
|---|---|---|
| Linear-Gaussian SCM & parameter allocation (§265) | `src/torchoed/causal.py` | **Merged** (`intervention_allocation`, parent covariances); §267 `graph_allocation` (PR #1864) and §268 `effect_allocation` (PR #1866) are unmerged PRs |
| Away-step Frank–Wolfe on simplex | `src/torchoed/solvers/frank_wolfe.py` | **Direct reuse / consolidation candidate** (simplex AFW loop currently duplicated in `causal.py`) |
| Bayesian EIG estimators | `src/torchoed/bayes.py` | **Direct reuse** for non-Gaussian or unknown-weight graph EIG once interventional likelihoods are supplied |
| Decision-focused EVSI | `src/torchoed/criteria/decision.py` | **Direct reuse** (`evsi`, `robust_evsi`, `gaussian_evsi`) for downstream policy decisions under causal models |
| Weighted information matrices | `src/torchoed/operators/information.py` | **Partial reuse** (row-weighted `X^T W X`; causal regimes have matrix-valued parent covariances per node) |
| Unknown-weight graph posteriors, costs/integer counts, confounders | — | **Missing** (tracked in #1856, #1868, and future gates) |

## 2. Literature and maintained tools

| Work / package | Role | Latest version & date | Licence | Dev oracle role / opened source |
|---|---|---|---|---|
| ABCD-strategy (Agrawal et al., 2019) | Active Bayesian causal discovery via EIG over DAGs | Paper (2019) | — | Reference formulation; [arXiv:1902.10347](https://arxiv.org/abs/1902.10347) (`NOT_RUN`, not opened) |
| Causal BED / CBED (Tigas et al., 2022) | Sequential Bayesian experimental design for causal discovery | Paper (2022) | — | Reference formulation; [arXiv:2203.02016](https://arxiv.org/abs/2203.02016) (`NOT_RUN`, not opened) |
| GIES (Hauser & Bühlmann, 2012) | Greedy interventional equivalence search and scoring | Paper (2012) | — | Interventional Markov equivalence classes; [JMLR](https://jmlr.org/papers/v13/hauser12a.html) (`NOT_RUN`, not opened) |
| Batch intervention selection (Sussex et al., 2021) | Submodular/batch active intervention design | Paper (2021) | — | Batch acquisition reference; [arXiv:2102.07817](https://arxiv.org/abs/2102.07817) (`NOT_RUN`, not opened) |
| `causal-learn` | Constraint/score-based causal discovery (PC, GES, LiNGAM) | `0.1.4.8` (`2026-07-11`) | MIT | Structure-learning baseline; opened [PyPI JSON](https://pypi.org/pypi/causal-learn/json) |
| `dowhy` | Causal graph modeling, identification, refutation | `0.14` (`2025-11-08`) | MIT | Identification / effect-estimation oracle; opened [PyPI JSON](https://pypi.org/pypi/dowhy/json) |
| `gcastle` | Gradient- and score-based DAG discovery (NOTEARS, GOLEM) | `1.0.4` (`2025-03-07`) | Apache-2.0 | Continuous DAG discovery reference; opened [PyPI JSON](https://pypi.org/pypi/gcastle/json) |
| `pgmpy` | Discrete/Gaussian BNs, exact inference, do-calculus | `1.1.2` (`2026-04-30`) | MIT | Exact discrete/Gaussian BN oracle; opened [PyPI JSON](https://pypi.org/pypi/pgmpy/json) |
| `cdt` | Causal Discovery Toolbox wrappers | `0.6.0` (`2022-08-23`) | Apache-2.0 | Legacy wrapper reference; opened [PyPI JSON](https://pypi.org/pypi/cdt/json) |

## 3. Identification assumptions and hidden-confounder example

- **Causal sufficiency (no hidden confounders):** without it, §265 parent-regression information, §267 graph likelihoods, and §268 total-effect variance formulas are biased because error terms correlate with parents.
- **Acyclicity (DAG):** without it, topological ordering, exact likelihood factorisation, and the $(I - W)^{-1}$ total-effect map in §265/§268 fail.
- **Hard interventions with known targets:** soft or uncertain-target interventions do not sever incoming edges, invalidating the mutilated-graph covariance in §265–§268.
- **Known noise variances:** unknown $\sigma_j^2$ couples variance estimation with edge weights, breaking the closed-form Fisher blocks in §265/§268 and exact Gaussian log-likelihoods in §267.
- **Known parameters for §267:** when edge weights are unknown, the graph marginal likelihood requires integrating over weights rather than evaluating fixed-parameter Gaussian laws.

**Hidden confounder failure:** In $X_1 = U + \varepsilon_1$, $X_2 = w X_1 + U + \varepsilon_2$ with independent zero-mean $U, \varepsilon_1, \varepsilon_2$, observational OLS of $X_2$ on $X_1$ converges to $\operatorname{Cov}(X_1, X_2)/\operatorname{Var}(X_1) = w + \operatorname{Var}(U)/(\operatorname{Var}(U) + \sigma_1^2)$, biasing $w$ upward whenever $\operatorname{Var}(U) > 0$. Intervening $\mathrm{do}(X_1 = x)$ removes $U$ from $X_1$, so $\mathbb{E}[X_2 \mid \mathrm{do}(X_1 = x)] = w x$ recovers $w$ unbiasedly. For $w = 1.5, \operatorname{Var}(U) = 1.0, \sigma_1^2 = 1.0$, `smoke.py` verifies observational slope `2.0000` (MC `1.9998`) vs interventional slope `1.5000` (MC `1.4963`).

## 4. Exact discrete smoke (`smoke.py`)

Two binary nodes, uniform prior over $\{\emptyset, 1 \to 2, 2 \to 1\}$, $P(X_1 = 1) = 1/2$, $P(X_2 = 1 \mid X_1 = x) = 1/4 + x/2$ (and symmetric for $2 \to 1$), enumerated in exact `fractions.Fraction`. Connected graphs share the identical observational law and equal $n = 1$ posteriors at $\emptyset$ (`PASS`).

| Regime | $n = 1$ $I(G; D)$ (nats) | $n = 2$ $I(G; D)$ (nats) | Max $|I - (H(G) - \mathbb{E}[H(G \mid D)])|$ |
|---|---:|---:|---:|
| $\emptyset$ (observational) | `0.030575011696` | `0.059214517519` | `3.30e-16` |
| $\mathrm{do}(X_1 = 1)$ | `0.029650097412` | `0.057670006112` | `1.46e-16` |
| $\mathrm{do}(X_2 = 1)$ | `0.029650097412` | `0.057670006112` | `1.32e-16` |

## 5. Gaps for later gates

- Unknown edge weights and nonlinear mechanisms in graph posteriors (#1856).
- Intervention costs, integer sample counts, and exact discrete causal oracle (#1868).
- Hidden confounders (ADMG / instrumental-variable identification).
- Soft / imperfect interventions with unknown shift or variance change.
