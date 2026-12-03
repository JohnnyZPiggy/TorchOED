<div align="center">

<img src="website/assets/torchoed-banner.png" alt="TorchOED — 基于 PyTorch 的最优实验设计" width="760">

**为每个最优设计提供效率证书。**

[![CI](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml)
[![文档](https://img.shields.io/badge/docs-online-blue)](https://johnnyzpiggy.github.io/TorchOED/)
[![TestPyPI](https://img.shields.io/badge/TestPyPI-0.10.0-orange)](https://test.pypi.org/project/torchoed/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · **简体中文** · [Français](README.fr.md) · [Deutsch](README.de.md)

[中文快速入门](https://johnnyzpiggy.github.io/TorchOED/zh/) ·
[工业实验设计指南](https://johnnyzpiggy.github.io/TorchOED/industrial/) ·
[PyDOE 迁移指南](https://johnnyzpiggy.github.io/TorchOED/pydoe/) ·
[功能矩阵](docs/CAPABILITY_MATRIX.md) ·
[发展路线图](docs/VISION.md)

</div>

TorchOED 是一个基于 PyTorch 的开源最优实验设计（Optimal Experimental Design，OED）工具包。它帮助科研人员和工程师在有限的实验预算下选择实验条件，以更有效地估计模型参数或提高预测精度。它将经典实验设计、工业实验设计和基于 PyTorch 模型的实验设计统一到张量 API 中。

## 为什么使用 TorchOED？

| 特点 | 说明 |
|---|---|
| 🎓 **具有数学保证的实验设计** | 每个最优设计都附带一个经过证明的效率下界（基于等价定理和对偶性），告诉你它离理论最优最多差多少。其他工具生成的设计也可以用它来认证。 |
| 🏭 **工业实验设计** | 支持区组设计、裂区设计（难以改变的因素）、混料及混料–过程变量设计、协变量、部分因子设计及混杂结构、Plackett–Burman、中心复合、Box–Behnken、确定性筛选设计、空间填充设计、功效分析与设计诊断。 |
| 🔥 **连接 PyTorch 模型** | `jacobian_features(model, X)` 利用自动微分构造局部设计所需的模型雅可比特征；`next_batch` 支持在逐批实验流程中选择下一批实验。 |
| ⚡ **GPU 加速** | 交换搜索可在 GPU 上运行：五因素、十万个候选点的 D-最优设计，TorchOED 约三分钟完成，PyDOE 超时。详见下方基准测试。 |

运行时只依赖 `torch>=2.2`，要求 Python 3.11 或更高版本。已在 Linux、Windows 和 macOS 上测试。

## 安装

当前 TestPyPI 预发行版本为 0.10.0：

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0
```

也可以从源码安装：

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
pip install -e TorchOED
```

## 快速入门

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

### 区组与裂区设计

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

## 核心功能

| 功能 | 主要 API |
|---|---|
| 最优实验设计 | `optimal_design`（D、A、I、复合准则及混杂惩罚；区组、整区、协变量、增补设计）、`next_batch` |
| 经典实验设计 | `full_factorial`、`ff2n`、`fractional_factorial`、`fold_over`、`plackett_burman`、`central_composite`、`box_behnken`、`definitive_screening`、`lhs`、`sobol` |
| 混料设计 | `simplex_lattice`、`simplex_centroid`、`mixture_vertices`、`scheffe_features`、`mixture_process_features` |
| 模型与特征 | `polynomial_features`、`effects_coding`、`feasible_candidates`、`jacobian_features` |
| 设计评价 | `design_diagnostics`（相关性、方差膨胀因子、预测方差、功效）、`word_length_pattern`、D/A/E/c/G/V/I 准则 |

各功能的实现、效率证书、GPU 支持及外部验证状态见[功能矩阵](docs/CAPABILITY_MATRIX.md)。

## 基准测试

与 PyDOE 1.6.0 对比：D-最优完整二次模型，随机候选点，同一 Colab 主机（Tesla T4），每次重启的耗时。[完整报告](reports/w5-crossover/run2-summary.md)。

| 因素数 | 候选点数 | PyDOE（三次中最快） | TorchOED CPU | TorchOED GPU |
|---|---:|---:|---:|---:|
| 3 | 1,000 | 4.5 s | **0.7 s** | 1.0 s |
| 5 | 1,000 | 7.3 s | **0.8 s** | 1.7 s |
| 5 | 10,000 | 199 s | 41 s | **9.2 s** |
| 5 | 100,000 | 超时（超过 30 分钟） | 超时 | **188 s** |

在双方均完成的五组测试中，四组 TorchOED 的设计目标值不低于 PyDOE；三因素、十万个候选点的案例则略低于 PyDOE 的 `fedorov`（对数行列式 21.75 对 21.77）。这些 TorchOED 设计的效率下界约为 0.97。

**与 R 工具包交叉验证：** FrF2 部分因子设计 22/22、Plackett–Burman 3/3 一致；rsm 的中心复合和 Box–Behnken 参考案例全部匹配；一项区组响应面案例的 D-准则高于 AlgDesign 的 `optBlock`（对数行列式 18.03 对 16.78）；skpr 文档中的裂区设计案例完全匹配。每次外部运行都记录了 R 和工具包的精确版本。详见[实验报告](reports/README.md)。

## 开发方式与项目状态

TorchOED 由一名博士研究人员带领一组 AI 智能体开发：架构师智能体编写数学规范，并在精确的提交上审查每个 PR；工程师智能体负责实现、测试和基准测试。每次合并都要求 Linux、Windows 和 macOS 上的 CI 全部通过；每个新公式都用精确有理数或穷举方法验证；冻结的留出案例每周运行一次并原样报告。全过程公开在 Issues 和 Pull Requests 中。

目前处于 1.0 之前的阶段，API 可能调整。接下来是空间填充设计、贝叶斯实验设计、GLM 模拟功效分析、最小二乘与 REML 分析、TorchOED Studio，以及 GPU 上的贝叶斯和极小极大设计，然后在 PyPI 发布 1.0。详见[路线图](docs/VISION.md)。

[TorchOED Studio 在线回放演示](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [中文快速入门](https://johnnyzpiggy.github.io/TorchOED/zh/)

## 许可证

[MIT](LICENSE)
