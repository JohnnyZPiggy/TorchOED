# TorchOED（简体中文）

[English](../index.md) · **简体中文** · [Français](../fr/index.md) · [Deutsch](../de/index.md)

![TorchOED](../assets/torchoed-banner.png)

**面向大规模计算的最优实验设计与数学效率证书。**

TorchOED 是基于 PyTorch 的开源科学计算框架，融合最优实验设计、数学优化与 GPU 高性能计算。统一张量 API 连接经典与工业 DOE、模型驱动实验、鲁棒优化和贝叶斯信息增益。

!!! info "项目状态"
    TestPyPI 预发行版 **0.10.0** · `main` **0.11.0 候选版**（非正式 PyPI 发行版）· Python ≥ 3.11 · PyTorch ≥ 2.2。科研成果对应 `main` 开发分支。

## 🔬 科研成果

| **10,000,000** | **32.35×** | **99.9999%** | **162** | **146** |
|:---:|:---:|:---:|:---:|:---:|
| 已求解候选点规模 | A100 加速比¹ | 效率目标¹² | 标准基准问题 | 公开 API 函数 |

main 开发分支科研成果 · 2026 年 12 月 25 日。

## ⚡ cuOED · GPU 高性能优化

![GPU speedup](../assets/gpu-speedup.svg)

百万候选点 A-optimal Pairwise 求解时间中位数：**A100 5.23 秒**，**CPU 168.63 秒**。D/A/I 低秩敏感度更新将主要更新复杂度从 O(mp²) 降至 O(mp + p²)，结合周期性 Cholesky 刷新与双精度效率计算。当前 GPU 引擎采用 PyTorch CUDA 算子。

¹ 经典 A-optimal pairwise，10⁶ 候选点，p = 10，Float64，同一 A100-SXM4-40GB / 12 线程 Xeon 主机五个配对加速比中位数，2026-12-07（[报告](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu/summary.md)）。² 经典 D/A、Pairwise/Away-step：10⁴–10⁶ 规模 120/120 通过；10⁷ 在 L4/T4 累计 12/12 通过（[run 2](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run2/summary.md)、[run 3](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run3/summary.md)、[run 4](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run4/summary.md)）。效率下界目标 ≥ 1 − 10⁻⁶；标准化 Maximin 证书单独统计。

## 🧭 研究方向

- **优化理论：** 带证书精确/近似 DOE、连续包络、鲁棒 Maximin 与多目标前沿。
- **GPU 计算：** cuOED PyTorch CUDA 求解器、低秩敏感度更新与百万至千万候选点扩展。
- **AI 与数据选择：** 带证书 log-det 选择、可微与决策导向层以及失效区间诊断。
- **因果与贝叶斯 OED：** 混杂下干预/效应分配、解析/变分 EIG、量子与反问题。

## 📄 旗舰论文与归档报告

唯一在写的旗舰手稿：**L18 — TorchOED: a PyTorch-native framework for certified, scalable and differentiable optimal experimental design**（[`paper/`](https://github.com/JohnnyZPiggy/TorchOED/tree/main/paper/)）。早期独立草稿已原样归档为内部技术报告，见 [`report/`](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/)；状态以[论文流水线注册表](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/PAPER_PIPELINE.md)为准（草稿结论不作为既定成果；正式投稿与预印本由 Scientist 决定）：

- [L11](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/L11/) — *When Loose Information Surrogates Mislead: Skewed-Prior Regret Maps and Two-Stage Causal Graph Discrimination*（归档技术报告）
- [L07](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/L07/) — *Certified Finite-Scenario Standardized Maximin Optimal Design at Scale via Active-Set Screening and Outward Floating-Point Envelopes*（归档技术报告）
- [L14](https://github.com/JohnnyZPiggy/TorchOED/tree/main/report/L14/) — *Why Information-Optimal Subset Selection Loses to Random Sampling: Outlier Amplification, Label Shift, and Failure of Quota Repairs*（归档技术报告）

## 🌐 科研生态

![TorchOED research ecosystem](../assets/research-ecosystem.svg)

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
| 🔁 **可微与决策导向 OED** | D/A/I 隐式微分与熵正则设计层；带证书的 EVSI，以及 TV、KL、Wasserstein 球上的鲁棒 EVSI。 |
| 🎚️ **多目标 OED** | 带证书的 D–A、D–E、成本–信息与鲁棒 Pareto 前沿，含整数化损失界；Studio 权衡前沿。 |
| 📚 **训练数据选择** | 带证书的 log-det 选择，支持 token 预算、分组配额及惰性/随机贪婪，可扩展至 10⁶ 行。 |
| 🧬 **因果 OED** | 线性高斯 SCM 的干预、图结构与效应分配，隐藏混杂及后验鲁棒两阶段设计。 |
| ⚛️ **量子 OED** | 量子层析 Fisher 信息，抗噪声与有限测量次数的测量分配。 |
| 🧪 **反问题与在线实验** | 传感器布置、采样时间、输入设计与群体 PK/PD；A/B 检验功效、CUPED、随机化与序贯检验。 |

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [🧬 因果](https://johnnyzpiggy.github.io/TorchOED/causal/) · [⚛️ 量子](https://johnnyzpiggy.github.io/TorchOED/quantum/) · [🎚️ 多目标](https://johnnyzpiggy.github.io/TorchOED/multi_objective/)

## 🆕 最新进展 · 2026 年 12 月

Phase S 研究计划于 2026 年 12 月 16 日启动，聚焦百万候选点上的带证书设计、后验鲁棒因果设计与代理遗憾图。

- **百万候选点带证书 Maximin：** §306 惰性证书扫描使 S1-M2 D-最优 Maximin 设计在 CPU 上提速 1.52 倍（[CHANGELOG](https://github.com/JohnnyZPiggy/TorchOED/blob/main/CHANGELOG.md)，PR #2152）、在 Tesla T4 上提速 1.362 倍（A-最优 1.069 倍；[报告](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/s1-lazy-cuda/summary.md)，PR #2153）；局部子问题热启动使 A-最优 CPU 时间缩短 23.1%（[CHANGELOG](https://github.com/JohnnyZPiggy/TorchOED/blob/main/CHANGELOG.md)，PR #2159）。
- **Tesla T4 上的百万级 A-最优：** Away-step 求解器在 81.6 秒内证明效率 0.999999999，显存占用 504 MiB（[报告](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-cuda-a-1e6/summary.md)）。
- **因果 OED（CPU 单线程）：** 三阶段效应工作流在 1,000 次重复中 12 组案例–策略全部校准，自适应分配在每个案例上都降低了后验方差（[报告](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p16-effect-workflow/summary.md)）。
- **小维认证遗憾表（CPU，2026-12-25）：** 600 个冻结 K = 3 单元上组合认证比最小 ρ/r̂ 0.546528、中位 0.995784（[报告](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/s-rq2-small-n-cert6/summary.md)，PR #2362）。
- **`main` 上的 0.11.0 候选版：** 整合 P5–P17 各阶段，[公开函数 146 个](https://github.com/JohnnyZPiggy/TorchOED/blob/main/tests/api_signatures.json)，无移除（[CHANGELOG](https://github.com/JohnnyZPiggy/TorchOED/blob/main/CHANGELOG.md)；非正式 PyPI 发行版）。

## 📊 可复现科研证据

[A100 性能曲线](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu/summary.md) · [L4 千万级实验](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run2/summary.md) · [T4 第三轮](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run3/summary.md) · [T4 第四轮](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [技术报告](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/TECH_REPORT.md) · [S1 惰性扫描](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/s1-lazy-cuda/summary.md) · [T4 百万级 A-最优](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-cuda-a-1e6/summary.md) · [因果工作流](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p16-effect-workflow/summary.md)

## 📦 安装

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0
```

或者从源码安装：

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
cd TorchOED
python -m pip install -e .
```

## 🚀 选择一个 D-最优实验设计

以下示例在两个因素各有三个水平的候选网格中，为完整二次模型选择七次实验：

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design
C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D", generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist(), result["objective"], result["efficiency_lower_bound"])
```

`ids` 是所选实验在特征矩阵 F 中的行号；对 D-准则，`objective` 是对数行列式。`efficiency_lower_bound` 是经过证明的效率下界：这个设计的效率至少有这么高。用相同种子重新创建随机数生成器即可复现结果。

## 📚 进一步了解

以下详细文档目前为英文：

- [最优性准则](../criteria.md)
- [增补设计与约束](../augmentation.md)
- [PyTorch 模型与序贯实验](../closed_loop.md)
- [工业实验设计](../industrial.md)
- [空间填充设计](../space_filling.md)
- [与 PyDOE 的比较](../pydoe.md)
- [基准测试与验证](../benchmarks.md)
- [API 参考](../api.md)

完整的项目介绍、功能列表和开发路线图见 [GitHub 中文 README](https://github.com/JohnnyZPiggy/TorchOED/blob/main/README.zh-CN.md)。

## 🖥️ TorchOED Studio

[在线回放演示（E1 ChemReact、E2 Oats）](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

**在本地运行 Studio：** 在源码目录中执行

```bash
pip install -e . -e studio
torchoed-studio --port 8000
```

然后打开 <http://127.0.0.1:8000>。Studio 完全在本机运行，调用公开的 `torchoed` API。
