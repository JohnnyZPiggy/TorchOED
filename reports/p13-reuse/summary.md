# P13 decision-focused reuse

Run `python reports/p13-reuse/check.py` from this checkout with CPU Torch and pip installed. The successful probes used Linux x86-64 under WSL on an AMD Ryzen 7 4800H, Python 3.12.3, Torch 2.15.0+cpu, and main `aff5c0501fb4921bc97e13e9b51f266c7494ab0a`.

The script's exact fraction is **6/25**. Prior optimal classification utility is 0.60. After observing the binary experiment the total expected optimal utility is 0.84. The BoTorch smoke uses a custom binary fantasy model, enumerates the best action for each outcome, and passes the fantasy actions to one-shot KG. The Pyro smoke enumerates the joint distribution and aggregates terminal utility in Torch. Pyro's native OED module supplies entropy-based EIG; the EVSI utility aggregation is specific to the probe. [BoTorch KG implementation](https://botorch.readthedocs.io/en/stable/_modules/botorch/acquisition/knowledge_gradient.html) · [Pyro OED documentation](https://docs.pyro.ai/en/stable/contrib.oed.html)

The single-experiment toy has no fidelity coordinate or fidelity cost. `qMultiFidelityKnowledgeGradient` was therefore not run. `qJointEntropySearch` measures information about optimal input-output pairs, so it was not scored against the terminal-utility EVSI oracle. [BoTorch multi-fidelity KG](https://botorch.org/docs/next/tutorials/multi_fidelity_bo) · [BoTorch joint entropy search](https://botorch.readthedocs.io/en/stable/_modules/botorch/acquisition/joint_entropy_search.html)

| Candidate and release | License | Declared Python / Torch | Install | EVSI, absolute error, wall | Backend and reuse |
|---|---|---|---|---|---|
| [BoTorch 0.18.1, 2026-06-08](https://pypi.org/pypi/botorch/json) | MIT | Python ≥3.11, Torch ≥2.4 | PASS | 0.24, 0, 1.11535 s | Torch and GPyTorch model/acquisition abstractions; the smoke used Torch, the package also supplies SciPy-based acquisition optimization. |
| [Pyro 1.9.2, 2026-10-03](https://pypi.org/pypi/pyro-ppl/json) | Apache-2.0 | Python ≥3.8, Torch ≥2.0 | PASS | 0.2400000000000001, 1.11e-16, 0.401138 s | Torch-based enumeration and EIG estimators. The probe used Torch for utility aggregation. |
| [PyEPO 2.2.7, 2026-07-02](https://pypi.org/pypi/pyepo/json) | MIT | Python ≥3.9, Torch ≥1.13.1 | PASS | NOT_RUN. Its supervised decision losses do not specify an experiment or posterior. | Differentiable optimization and decision losses. PyEPO supports external mathematical-programming solvers and a JAX interface. |
| [CVXPYlayers 1.3.0, 2026-11-16](https://pypi.org/pypi/cvxpylayers/json) | Apache-2.0 | Python ≥3.11, Torch extra ≥2.4 | P12 reuse evidence | NOT_RUN in P13. P12 recorded an install failure on its host. | Convex differentiation with a separate conic numerical backend. |
| [Ax 1.3.1, 2026-06-09](https://pypi.org/pypi/ax-platform/json) | MIT | Python ≥3.11, Torch through BoTorch | NOT_RUN | NOT_RUN. No separate native binary EVSI objective identified. | Ax orchestrates BoTorch acquisition and candidate generation. |
| `torch.func`, bundled with the observed Torch 2.15.0 | BSD-3-Clause | Same as Torch | P12 reuse evidence | NOT_RUN in P13. | Torch-only differentiation transforms. |

The Windows install attempt reached its 200 s pip subprocess cap. The Linux attempt uses a separate throw-away venv for each candidate, sharing the already installed CPU Torch through a path entry. The Linux host lacks system `ensurepip`, so the script uses the existing pip through that same path entry. The CVXPYlayers and Torch observations are from the [P12 reuse report](../p12-reuse/summary.md). [Ax modular BoTorch documentation](https://ax.dev/docs/tutorials/modular_botorch/) · [PyEPO documentation](https://khalil-research.github.io/PyEPO/)

## Published baselines present in the candidate documentation

- One-shot Knowledge Gradient (Balandat et al., 2020). [BoTorch paper](https://arxiv.org/abs/1910.06403)
- Continuous-fidelity Knowledge Gradient (Wu and Frazier, 2017) and practical multi-fidelity Bayesian optimization (Wu et al., 2019). [BoTorch multi-fidelity tutorial and references](https://botorch.org/docs/next/tutorials/multi_fidelity_bo)
- Smart Predict-then-Optimize and its SPO+ surrogate (Elmachtoub and Grigas, 2022). [PyEPO documentation](https://khalil-research.github.io/PyEPO/content/getting_started/methods/surrogate.html) · [SPO paper](https://arxiv.org/abs/1710.08005)
