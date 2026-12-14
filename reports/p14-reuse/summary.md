# P14 data-selection reuse

Run python reports/p14-reuse/check.py from a Linux environment with CPU Torch and pip. The probes used WSL x86-64 on AMD Ryzen 7 4800H, Python 3.12.3, Torch 2.15.0+cpu, and main 64f022fd8d73261da7f529eefa79ded61d1230be. Package probes used separate temporary environments with the existing CPU Torch installation on their import path.

For seed 1414, the exact maximum over 495 subsets was 6.725064480930012 at indices (1, 3, 7, 11). Torch greedy selected (1, 3, 11, 7) and returned the same value. The package with the documented logdet selector did not install before the configured timeout, so no package value is reported.

| Candidate and release | License | Declared Python / Torch | Install | Same-objective smoke | Numerical backend and reuse |
|---|---|---|---|---|---|
| [Submodlib-py 0.0.3, 2025-05-14](https://pypi.org/project/submodlib-py/) | MIT | Python ≥3.8, no Torch requirement | FAIL, 95 s pip limit | NOT_RUN, installation timed out | C++ and NumPy. Its dense LogDeterminantFunction accepts the embedding Gram kernel and ridge term through a thin adapter. [LogDet documentation](https://submodlib.readthedocs.io/en/latest/functions/logDeterminant.html) |
| [Apricot-select 0.6.1, 2021-02-18](https://pypi.org/project/apricot-select/) | MIT | Python and Torch versions unspecified by PyPI | PASS | NOT_RUN, no logdet selector identified | NumPy and Numba. Facility location is a separate baseline. [Source](https://github.com/jmschrei/apricot) |
| [CORDS 0.0.4, 2022-05-13](https://pypi.org/project/cords/) | MIT | Python unspecified by PyPI, Torch ≥1.8 | FAIL, no distribution for torchtext~=0.10.1 on this host | NOT_RUN | Torch and Apricot. Training-aware coreset strategies are separate baselines. [Source](https://github.com/decile-team/cords) |
| [PyPI deepcore 1.2.2, 2025-03-31](https://pypi.org/project/deepcore/) | MIT metadata | Python ≥3.6, no Torch requirement declared | PASS for the PyPI name | NOT_RUN, PyPI metadata did not establish identity with the coreset repository | The coreset library uses Torch. Its published facility-location and gradient-matching strategies are separate baselines. [DeepCore source](https://github.com/PatrickZH/DeepCore) |
| [LESS](https://github.com/princeton-nlp/LESS) | MIT | Torch/Transformers from source requirements | NOT_RUN, source project rather than the unrelated PyPI less distribution | NOT_RUN, gradient similarity rather than logdet | Torch gradient datastore and selection pipeline. Potential separate baseline. |
| [DSIR data-selection 1.0.3, 2023-11-12](https://pypi.org/project/data-selection/) | MIT | Python ≥3.6, no Torch requirement | PASS | NOT_RUN, importance resampling | NumPy-based hashed features and importance resampling. Potential separate baseline. [DSIR source](https://github.com/p-lambda/dsir) |
| [TRAK traker 0.3.2, 2024-01-17](https://pypi.org/project/traker/) | MIT | Python and Torch versions unspecified by PyPI | PASS | NOT_RUN, attribution rather than a logdet selector | Torch and optional native projection kernels. Potential attribution baseline. [TRAK source](https://github.com/MadryLab/trak) |

| W87 resource | License | Size | Download metadata |
|---|---|---|---|
| [SmolLM2-135M causal LM](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/main) | Apache-2.0 | 135M parameters | 269,060,552 bytes for weights and 2,104,556 bytes for tokenizer JSON |
| [BANKING77 intent classification](https://huggingface.co/datasets/PolyAI/banking77) | CC BY 4.0 | 10,003 train + 3,080 test, 77 classes | 385,962 bytes across the two listed Parquet files |

Only model and dataset metadata were retrieved.

## Published baselines

- Greedy and lazy greedy submodular maximization, facility location, and graph cut. [Submodlib](https://arxiv.org/abs/2202.10680) · [Apricot](https://jmlr.org/papers/v21/19-467.html)
- GradMatch and GLISTER training-aware coresets. [CORDS](https://github.com/decile-team/cords) · [DeepCore](https://github.com/PatrickZH/DeepCore)
- LESS gradient-similarity selection. [Xia et al., ICML 2024](https://proceedings.mlr.press/v235/xia24c.html)
- DSIR importance resampling. [Xie et al., NeurIPS 2023](https://arxiv.org/abs/2302.03169)
- TRAK influence attribution. [Park et al., ICML 2023](https://proceedings.mlr.press/v202/park23c.html)
