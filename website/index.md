# TorchOED

**English** · [简体中文](zh/index.md) · [Français](fr/index.md) · [Deutsch](de/index.md)

![TorchOED](assets/torchoed-banner.png)

**Certified optimal experimental design at scale.**

TorchOED is a PyTorch-native scientific computing framework for optimal experimental design, mathematical optimization and GPU computing. A unified tensor API connects classical and industrial DOE, model-driven experiments, robust optimization and Bayesian information gain.

!!! info "Project status"
    TestPyPI pre-release **0.10.0** · Python ≥ 3.11 · PyTorch ≥ 2.2. The research highlights describe `main`.

## 🔬 Research highlights

| **10,000,000** | **32.35×** | **99.9999%** | **162** |
|:---:|:---:|:---:|:---:|
| Candidate points solved | A100 speedup¹ | Efficiency target¹² | Benchmark problems |

Research results from the main development branch · 8 December 2026.

## ⚡ cuOED · GPU-accelerated optimization

![GPU speedup](assets/gpu-speedup.svg)

At one million candidates, A-optimal pairwise median solve time is **5.23 s on A100** and **168.63 s on CPU**. Low-rank D/A/I sensitivity updates reduce the dominant update cost from O(mp²) to O(mp + p²), with periodic Cholesky refreshes and float64 efficiency evaluation. The current GPU engine uses PyTorch CUDA primitives.

¹ A-optimal pairwise solver, 1 million candidates, p = 10, float64, median of five paired CPU/GPU ratios on the same A100-SXM4-40GB / 12-thread Xeon host. ² D/A, pairwise/away-step, 120/120 runs at 10⁴–10⁶ candidates and 12/12 CUDA runs at 10⁷ across L4 and T4 sessions. Target: efficiency bound ≥ 1 − 10⁻⁶.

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

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/)

## 📊 Research evidence

[A100 scale curves](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu/summary.md) · [L4 ten-million probe](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run2/summary.md) · [T4 run 3](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run3/summary.md) · [T4 run 4](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Technical report](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/TECH_REPORT.md)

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
