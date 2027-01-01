# TorchOED

**English** · [简体中文](zh/index.md) · [Français](fr/index.md) · [Deutsch](de/index.md)

![TorchOED](assets/torchoed-banner.png)

**Certified optimal experimental design at scale.**

TorchOED is a PyTorch-native scientific computing framework for optimal experimental design, mathematical optimization and GPU computing. A unified tensor API connects classical and industrial DOE, model-driven experiments, robust optimization and Bayesian information gain.

!!! info "Project status"
    TestPyPI pre-release **0.10.0** · `main` **0.11.0 candidate** (not an official PyPI release) · Python ≥ 3.11 · PyTorch ≥ 2.2. The research highlights describe `main`.

## 🔬 Research highlights

| **10,000,000** | **32.35×** | **99.9999%** | **162** | **146** |
|:---:|:---:|:---:|:---:|:---:|
| Candidate points solved | A100 speedup¹ | Efficiency target¹² | Benchmark problems | Public API functions |

Research results from the main development branch · 25 December 2026.

## ⚡ cuOED · GPU-accelerated optimization

![GPU speedup](assets/gpu-speedup.svg)

At one million candidates, A-optimal pairwise median solve time is **5.23 s on A100** and **168.63 s on CPU**. Low-rank D/A/I sensitivity updates reduce the dominant update cost from O(mp²) to O(mp + p²), with periodic Cholesky refreshes and float64 efficiency evaluation. The current GPU engine uses PyTorch CUDA primitives.

¹ Classical A-optimal pairwise solver, 10⁶ candidates, p = 10, float64, median of 5 paired CPU/GPU ratios on one A100-SXM4-40GB / 12-thread Xeon host, 2026-12-07 ([report](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu/summary.md)). ² Classical D/A, pairwise/away-step: 120/120 runs at 10⁴–10⁶ and 12/12 CUDA runs at 10⁷ across L4/T4 sessions ([run 2](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run2/summary.md), [run 3](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run3/summary.md), [run 4](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run4/summary.md)). Target efficiency bound ≥ 1 − 10⁻⁶; standardized maximin certificates are tracked separately.

## 🧭 Research directions

- **Optimization Theory:** certified exact/approximate DOE, continuous enclosures, robust maximin, and multi-objective frontiers.
- **GPU Computing:** cuOED PyTorch CUDA solvers, low-rank sensitivity updates, and million-to-ten-million candidate scaling.
- **AI & Data Selection:** certified log-det selection, differentiable/decision-focused layers, and failure-regime diagnostics.
- **Causal & Bayesian OED:** intervention/effect allocation under confounding, analytic/variational EIG, quantum and inverse problems.

## 📄 Flagship paper and archived reports

One flagship manuscript is in preparation: **L18 — TorchOED: a PyTorch-native framework for certified, scalable and differentiable optimal experimental design** ([`paper/`](https://github.com/JohnnyZPiggy/TorchOED/tree/main/paper/)). Earlier stand-alone drafts are archived unchanged as internal technical reports in [`report/`](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/); see the [paper pipeline registry](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/PAPER_PIPELINE.md) (no draft claim is treated as an established result; formal submission and preprints remain Scientist decisions):

- [L11](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/L11/) — *When Loose Information Surrogates Mislead: Skewed-Prior Regret Maps and Two-Stage Causal Graph Discrimination* (archived technical report)
- [L07](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/L07/) — *Certified Finite-Scenario Standardized Maximin Optimal Design at Scale via Active-Set Screening and Outward Floating-Point Envelopes* (archived technical report)
- [L14](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/L14/) — *Why Information-Optimal Subset Selection Loses to Random Sampling: Outlier Amplification, Label Shift, and Failure of Quota Repairs* (archived technical report)

## 🌐 Research ecosystem

![TorchOED research ecosystem](assets/research-ecosystem.svg)

| Module | What's inside |
|---|---|
| 🎯 **TorchOED Core** | Exact, approximate and industrial DOE: D/A/I/E, constrained designs, blocks, split-plots, mixtures, screening, model-driven sequential design. |
| ⚡ **cuOED** | GPU pairwise and away-step Frank–Wolfe, multiplicative optimization, low-rank updates and exact line searches. |
| 🛡️ **Robust OED** | Finite-scenario standardized maximin design, inexact local-normalizer bounds, rounding and parameter-box lower bounds. |
| 🧠 **Bayesian OED** | Analytic linear-Gaussian EIG, greedy selection, NMC, PCE, variational posterior and marginal bounds. |
| 📐 **Continuous OED** | Grid-free sensitivity enclosures on boxes, balls and simplices; 10/10 tested continuous-simplex D/I cases achieve efficiency ≥ 0.999999. |
| 🖥️ **TorchOED Studio** | Interactive design, evaluation, comparison, export, least squares, REML and prediction profiler. |
| 📊 **OEDBench** | 162 catalogue problems: 18 continuous cube, 99 finite cube/simplex and 45 ball-grid. R OptimalDesign matches all 144 finite problems across the original runs and extended-time reruns, with zero certificate violations. |
| 🤖 **MCP Server & R Bridge** | Stateless MCP tools for design and analysis; R integration via reticulate. Both replay 14 published Studio workflow steps. |
| 🔁 **Differentiable & decision-focused OED** | Implicit-differentiation D/A/I and entropic design layers; certified EVSI and robust EVSI over TV, KL and Wasserstein balls. |
| 🎚️ **Multi-objective OED** | Certified D–A, D–E, cost–information and robust Pareto fronts with integer rounding bounds; Studio trade-off front. |
| 📚 **Training-data selection** | Certified log-det selection with token budgets, group quotas and lazy or stochastic greedy, scaling to 10⁶ rows. |
| 🧬 **Causal OED** | Intervention, graph and effect allocation for linear-Gaussian SCMs, hidden confounding and posterior-robust two-stage designs. |
| ⚛️ **Quantum OED** | Tomography Fisher information with noise-robust and finite-shot measurement allocation. |
| 🧪 **Inverse problems & experimentation** | Sensor placement, sampling times, input design and population PK/PD; A/B power, CUPED, randomization and sequential tests. |

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [🧬 Causal](https://johnnyzpiggy.github.io/TorchOED/causal/) · [⚛️ Quantum](https://johnnyzpiggy.github.io/TorchOED/quantum/) · [🎚️ Multi-objective](https://johnnyzpiggy.github.io/TorchOED/multi_objective/)

## 🆕 Latest progress · December 2026

The Phase S research programme started on 16 December 2026: certified designs at one million candidates, posterior-robust causal design and surrogate regret maps.

- **Certified maximin at 10⁶ candidates:** the §306 lazy certificate scan certifies S1-M2 D-optimal maximin 1.52× faster on CPU ([CHANGELOG](https://github.com/JohnnyZPiggy/TorchOED/blob/main/CHANGELOG.md), PR #2152) and 1.362× faster on a Tesla T4 (A: 1.069×; [report](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/s1-lazy-cuda/summary.md), PR #2153); warm-started local solves cut A-optimal CPU time by 23.1 % ([CHANGELOG](https://github.com/JohnnyZPiggy/TorchOED/blob/main/CHANGELOG.md), PR #2159).
- **A-optimal at 10⁶ on a Tesla T4:** the away-step solver certifies efficiency 0.999999999 in 81.6 s with 504 MiB of GPU memory ([report](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-cuda-a-1e6/summary.md)).
- **Causal OED (CPU, 1 thread):** the three-stage effect workflow is calibrated on all 12 case–policy pairs over 1,000 replicates, and adaptive allocation lowers posterior variance on every case ([report](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p16-effect-workflow/summary.md)).
- **Small-dimension certified regret (CPU, 2026-12-25):** over 600 frozen K = 3 cells, the combined certified ratio achieves min ρ/r̂ 0.546528 and median 0.995784 ([report](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/s-rq2-small-n-cert6/summary.md), PR #2362).
- **0.11.0 candidate on `main`:** phases P5–P17 consolidated, [146 public functions](https://github.com/JohnnyZPiggy/TorchOED/blob/main/tests/api_signatures.json), no removals ([CHANGELOG](https://github.com/JohnnyZPiggy/TorchOED/blob/main/CHANGELOG.md); not an official PyPI release).

## 📊 Research evidence

[A100 scale curves](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu/summary.md) · [L4 ten-million probe](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run2/summary.md) · [T4 run 3](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run3/summary.md) · [T4 run 4](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Technical report](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/TECH_REPORT.md) · [S1 lazy scan](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/s1-lazy-cuda/summary.md) · [T4 A-optimal 10⁶](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-cuda-a-1e6/summary.md) · [Causal workflow](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p16-effect-workflow/summary.md)

## 📦 Install

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0
```

or from source:

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
cd TorchOED
python -m pip install -e .
```

## 🚀 Choose a D-optimal design

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design
C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D", generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist(), result["objective"], result["efficiency_lower_bound"])
```

`ids` indexes rows of F; `objective` is the log determinant for D. `efficiency_lower_bound` is a proved floor: the design is at least this efficient. Recreate the generator with the same seed to repeat a call.

Read [criteria](criteria.md), [augmentation and constraints](augmentation.md), [space-filling designs](space_filling.md), the [PyDOE comparison](pydoe.md), and the [API reference](api.md).

[TorchOED Studio replay demo (E1 ChemReact, E2 Oats)](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

**Run Studio locally** from a checkout:

```bash
pip install -e . -e studio
torchoed-studio --port 8000
```

Then open <http://127.0.0.1:8000>. Studio runs entirely on your machine and calls the public `torchoed` API.
