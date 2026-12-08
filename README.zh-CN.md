<div align="center">

<img src="website/assets/torchoed-banner.png" alt="TorchOED — 基于 PyTorch 的最优实验设计" width="760">

**面向大规模计算的最优实验设计与数学效率证书。**

[![CI](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml)
[![📚 文档](https://img.shields.io/badge/docs-online-blue)](https://johnnyzpiggy.github.io/TorchOED/)
[![TestPyPI](https://img.shields.io/badge/TestPyPI-0.10.0-orange)](https://test.pypi.org/project/torchoed/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · **简体中文** · [Français](README.fr.md) · [Deutsch](README.de.md)

[📚 中文快速入门](https://johnnyzpiggy.github.io/TorchOED/zh/) ·
[🏭 工业实验设计指南](https://johnnyzpiggy.github.io/TorchOED/industrial/) ·
[🐍 PyDOE 迁移指南](https://johnnyzpiggy.github.io/TorchOED/pydoe/) ·
[🧩 功能矩阵](docs/CAPABILITY_MATRIX.md) ·
[🧭 发展路线图](docs/VISION.md)

</div>

TorchOED 是基于 PyTorch 的开源科学计算框架，融合最优实验设计、数学优化与 GPU 高性能计算。统一张量 API 连接经典与工业 DOE、模型驱动实验、鲁棒优化和贝叶斯信息增益。

## 🔬 科研成果

| **10,000,000** | **32.35×** | **99.9999%** | **162** |
|:---:|:---:|:---:|:---:|
| 已求解候选点规模 | A100 加速比¹ | 效率目标¹² | 标准基准问题 |

main 开发分支科研成果 · 2026 年 12 月 8 日。

## ⚡ cuOED · GPU 高性能优化

![GPU speedup](website/assets/gpu-speedup.svg)

百万候选点 A-optimal Pairwise 求解时间中位数：**A100 5.23 秒**，**CPU 168.63 秒**。D/A/I 低秩敏感度更新将主要更新复杂度从 O(mp²) 降至 O(mp + p²)，结合周期性 Cholesky 刷新与双精度效率计算。当前 GPU 引擎采用 PyTorch CUDA 算子。

<sub>¹ A-optimal pairwise，100 万候选点，p = 10，Float64，同一 A100-SXM4-40GB / 12 线程 Xeon 主机上五个随机种子的配对加速比中位数。² D/A、Pairwise/Away-step：10⁴–10⁶ 规模 120/120 组通过；10⁷ 规模在 L4 与 T4 会话累计 12/12 组通过。效率下界目标 ≥ 1 − 10⁻⁶。</sub>

## 🌐 科研生态

![TorchOED research ecosystem](website/assets/research-ecosystem.svg)

| Module | 核心功能 |
|---|---|
| 🎯 **TorchOED Core** | 精确与近似最优设计 D/A/I/E、约束、区组、裂区、混料、筛选及模型驱动序贯实验。 |
| ⚡ **cuOED** | GPU Pairwise/Away-step Frank–Wolfe、乘法优化、低秩更新与解析步长。 |
| 🛡️ **Robust OED** | 有限情景标准化 Maximin、不精确局部归一化效率界、整数化与连续参数盒下界。 |
| 🧠 **Bayesian OED** | 解析线性高斯 EIG、贪婪选择、NMC、PCE、变分后验和边际信息增益界。 |
| 📐 **Continuous OED** | 超立方体、球体、单纯形的连续区域敏感度界；已测 10/10 个连续单纯形 D/I 案例效率下界 ≥ 0.999999。 |
| 🖥️ **TorchOED Studio** | 设计、评价、比较、导出、最小二乘、REML、预测分析。 |
| 📊 **OEDBench** | 162 个基准问题：18 个连续立方体、99 个有限立方体/单纯形、45 个球体网格。R OptimalDesign 在初次运行与延长时限重测中匹配全部 144 个有限候选问题，证书违反数为 0。 |
| 🤖 **MCP Server & R Bridge** | 无状态 MCP 设计分析工具与 reticulate R 接口，均复现 14 个已公开 Studio 工作流步骤。 |

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/)

## 📦 安装

当前 TestPyPI 预发行版本为 0.10.0：

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0
```

也可以从源码安装：

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
pip install -e TorchOED
```

## 🚀 快速入门

在两个因素各有三个水平的候选集合中，为完整二次模型选择七次实验，使设计尽可能接近 D-最优，并返回效率证书。

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design

C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D",
                        generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist())          # 选中的候选点行索引
print(result["efficiency_lower_bound"]) # 经过证明的 D-效率下界
```

将 `criterion` 改为 `"A"` 或 `"I"` 可使用其他最优性准则；通过 `fixed_ids=` 保留已完成的实验，或利用 `feasible_candidates` 限制候选点的可行范围。

### 🧪 区组与裂区设计

```python
import torch
from torchoed import full_factorial, optimal_design, polynomial_features

C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2, include_bias=False)
result = optimal_design(F, 8, blocks=[4, 4],
                        generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist())
```

这里将八次实验分为两个区组，例如两天各进行四次实验。裂区设计使用 `whole_plots=`、`hard=` 和 `eta=`；更多示例见[工业实验设计指南（英文）](https://johnnyzpiggy.github.io/TorchOED/industrial/)。

## 📊 可复现科研证据

[A100 性能曲线](reports/p5-approx-curves-gpu/summary.md) · [L4 千万级实验](reports/p5-approx-curves-gpu-run2/summary.md) · [T4 第三轮](reports/p5-approx-curves-gpu-run3/summary.md) · [T4 第四轮](reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [技术报告](docs/TECH_REPORT.md)

## 🤖 科研开发流程

由科研人员主导的 AI 智能体团队开展数学推导、独立验证、算法实现、精确参考解测试和可复现性能实验。各项能力的证据均记录于公开仓库。

## 🧭 项目状态

TestPyPI 预发行版本：**0.10.0**。最新研发功能及科研成果可从 `main` 分支获取。参见[详细路线图](docs/ROADMAP.md)与[🧩 功能矩阵](docs/CAPABILITY_MATRIX.md)。

## 📄 许可证

[MIT](LICENSE)
