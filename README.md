<div align="center">

<img src="website/assets/torchoed-banner.png" alt="TorchOED — Optimal Experimental Design in PyTorch" width="760">

**Certified optimal experimental design at scale.**

[![CI](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://johnnyzpiggy.github.io/TorchOED/)
[![TestPyPI](https://img.shields.io/badge/TestPyPI-0.10.0-orange)](https://test.pypi.org/project/torchoed/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**English** · [简体中文](README.zh-CN.md) · [Français](README.fr.md) · [Deutsch](README.de.md)

[📚 Documentation](https://johnnyzpiggy.github.io/TorchOED/) ·
[🏭 Industrial guide](https://johnnyzpiggy.github.io/TorchOED/industrial/) ·
[🐍 Coming from PyDOE](https://johnnyzpiggy.github.io/TorchOED/pydoe/) ·
[🧩 Capability matrix](docs/CAPABILITY_MATRIX.md) ·
[🧭 Roadmap](docs/VISION.md)

</div>

TorchOED is a PyTorch-native scientific computing framework for optimal experimental design, mathematical optimization and GPU computing. A unified tensor API connects classical and industrial DOE, model-driven experiments, robust optimization and Bayesian information gain.

## 🔬 Research highlights

| **10,000,000** | **32.35×** | **99.9999%** | **162** |
|:---:|:---:|:---:|:---:|
| Candidate points solved | A100 speedup¹ | Efficiency target¹² | Benchmark problems |

Research results from the main development branch · 8 December 2026.

## ⚡ cuOED · GPU-accelerated optimization

![GPU speedup](website/assets/gpu-speedup.svg)

At one million candidates, A-optimal pairwise median solve time is **5.23 s on A100** and **168.63 s on CPU**. Low-rank D/A/I sensitivity updates reduce the dominant update cost from O(mp²) to O(mp + p²), with periodic Cholesky refreshes and float64 efficiency evaluation. The current GPU engine uses PyTorch CUDA primitives.

<sub>¹ A-optimal pairwise solver, 1 million candidates, p = 10, float64, median of five paired CPU/GPU ratios on the same A100-SXM4-40GB / 12-thread Xeon host. ² D/A, pairwise/away-step, 120/120 runs at 10⁴–10⁶ candidates and 12/12 CUDA runs at 10⁷ across L4 and T4 sessions. Target: efficiency bound ≥ 1 − 10⁻⁶.</sub>

## 🌐 Research ecosystem

![TorchOED research ecosystem](website/assets/research-ecosystem.svg)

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

## 📦 Install

```sh
# Pre-release from TestPyPI
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0

# or from source
git clone https://github.com/JohnnyZPiggy/TorchOED.git
pip install -e TorchOED
```

The stable install names `torchoed[bayes]` (EIG estimators and sequential policies),
`torchoed[inverse]` (sensor placement, sampling times, input design, and population PK/PD),
and `torchoed[platform]` (A/B power, CUPED, randomization, sequential tests, and data
selection) add no dependencies today because these features use torch only.

## 🚀 Quick start

A D-optimal 7-run design for a full quadratic model in two factors, with its efficiency certificate:

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design

C = full_factorial((3, 3)).double() - 1          # 3×3 grid of candidate settings
F = polynomial_features(C, 2)                     # full quadratic model
result = optimal_design(F, 7, criterion="D",
                        generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist())                     # chosen candidate rows
print(result["efficiency_lower_bound"])           # proved lower bound on D-efficiency
```

Switch `criterion` to `"A"` or `"I"`, add `fixed_ids=` to augment runs you have already done, or restrict the candidates with `feasible_candidates` for constraints.

### 🧪 Blocks and split-plots

```python
import torch
from torchoed import full_factorial, optimal_design, polynomial_features

C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2, include_bias=False)   # blocks absorb the intercept
result = optimal_design(F, 8, blocks=[4, 4],         # two days of four runs
                        generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist())
```

Split-plot designs use `whole_plots=`, `hard=` and `eta=`; see the [industrial guide](https://johnnyzpiggy.github.io/TorchOED/industrial/) for split-plot, mixture, screening and power examples.

## 📊 Research evidence

[A100 scale curves](reports/p5-approx-curves-gpu/summary.md) · [L4 ten-million probe](reports/p5-approx-curves-gpu-run2/summary.md) · [T4 run 3](reports/p5-approx-curves-gpu-run3/summary.md) · [T4 run 4](reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Technical report](docs/TECH_REPORT.md)

## 🤖 Research workflow

A researcher-led AI agent team develops TorchOED through mathematical derivation, independent verification, implementation, exact oracles and reproducible benchmarks. The public repository records the evidence for each capability.

## 🧭 Project status

TestPyPI pre-release: **0.10.0**. The current development features and research results are available from `main`. See the [roadmap](docs/ROADMAP.md) and [capability matrix](docs/CAPABILITY_MATRIX.md).

## 📄 License

[MIT](LICENSE)
