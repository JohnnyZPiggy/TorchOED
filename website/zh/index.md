# TorchOED（简体中文）

[English](../index.md) · **简体中文** · [Français](../fr/index.md) · [Deutsch](../de/index.md)

![TorchOED](../assets/torchoed-banner.png)

**基于 PyTorch 的最优实验设计——为每个最优设计提供效率证书。**

TorchOED 帮助你决定应该开展哪些实验。它通过统一的张量 API 支持 D-、A-、I-最优设计、区组设计、裂区设计、混料设计、筛选与响应面设计、空间填充设计、功效分析及设计诊断，并可与 PyTorch 模型结合。每个最优设计都附有经过数学证明的效率下界。

!!! info "项目状态"
    0.8.0 是 [TestPyPI](https://test.pypi.org/project/torchoed/) 上的预发行版本；1.0 发布前 API 仍可能调整。要求 Python 3.11 或更高版本及 PyTorch 2.2 或更高版本。

## 安装

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.8.0
```

或者从源码安装：

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
cd TorchOED
python -m pip install -e .
```

## 选择一个 D-最优实验设计

以下示例在两个因素各有三个水平的候选网格中，为完整二次模型选择七次实验：

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design
C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D", generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist(), result["objective"], result["efficiency_lower_bound"])
```

其中 `ids` 是所选实验在特征矩阵 F 中的行索引；对于 D-准则，`objective` 是搜索所获得的对数行列式目标值。`efficiency_lower_bound` 是经过证明的效率下界，而非实际达到的效率，也不代表已经证明全局最优。搜索使用带随机种子的可行初始设计进行多次重启；若需复现结果，请重新创建相同种子的随机数生成器。

## 进一步了解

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

## TorchOED Studio

[在线回放演示（E1 ChemReact、E2 Oats）](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

**在本地运行 Studio：** 在源码目录中执行

```bash
pip install -e . -e studio
torchoed-studio --port 8000
```

打开 <http://127.0.0.1:8000>。服务仅绑定 127.0.0.1；Studio 只调用公开的 `torchoed` 函数，没有托管的在线后端服务。
