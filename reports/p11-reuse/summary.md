# P11 entry — optional accelerator reuse assessment

Environment: AMD Ryzen 7 4800H; Windows-11-10.0.26300-SP0; Python 3.14.6; torch 2.15.0+cpu; main `d05791ab77845679937208e05d4ee3a4e84e43c4`.
Wall time of the installation/smoke check: 275.163 s.

Command from the repository root:

```text
python reports/p11-reuse/check.py --out scratch/reuse.json --cpu "AMD Ryzen 7 4800H" --main-sha d05791ab77845679937208e05d4ee3a4e84e43c4
```

Each candidate used a fresh virtual environment, with the installed PyTorch and its existing
dependencies available through an inherited package path. For PyTorch features the pip requirement
reuses the installed distribution. Smoke timing includes initial invocation and compilation where
applicable. CUDA-only candidates have no CPU smoke. PyPI availability and vendor wheel support
are reported separately.

| Candidate and PyPI metadata | Licence and MIT coexistence | Python / PyTorch requirements | Device and upstream source | Install | CPU smoke | Inventory families | Wrapper |
|---|---|---|---|---|---|---|---|
| [torch.compile](https://pypi.org/pypi/torch/json) 2.15.0 (2026-10-28) | BSD-3-Clause; retain BSD notices and conditions | >=3.11 / ships with PyTorch | [CPU and CUDA; native compiler for 2.x](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler.html) | PASS | FAIL | Gram, reductions, projection, top-k | Wrap the measurable tensor-only helper |
| [triton](https://pypi.org/pypi/triton/json) 3.9.0 (2026-10-27) | MIT; retain the MIT notice | <3.16,>=3.11 / no torch requirement in metadata | [Linux CUDA/ROCm; CPU backend under development](https://github.com/triton-lang/triton#compatibility) | FAIL | NOT_RUN (CUDA-only candidate in this CPU check) | Gram, sensitivity/reductions | Optional launcher and torch tensor stride bridge |
| [pykeops](https://pypi.org/pypi/pykeops/json) 2.3 (2025-04-17) | MIT; retain the MIT notice | >=3.8 / no torch requirement in metadata | [CPU and CUDA; PyTorch binding](https://github.com/getkeops/keops) | PASS | FAIL | Sensitivity/reductions, top-k | Express candidate reductions as LazyTensor formulas |
| [linear_operator](https://pypi.org/pypi/linear-operator/json) 0.6.1 (2026-02-27) | MIT; retain the MIT notice | >=3.10 / torch>=2.0 | [CPU and CUDA through PyTorch](https://github.com/cornellius-gp/linear_operator) | PASS | PASS 0.6.1; 0.9439 s; max absolute difference 0 | Factorization/solve, low-rank updates | Expose information matvecs as a structured operator |
| [torch_sparse](https://pypi.org/pypi/torch-sparse/json) 0.6.18 (2023-10-06) | MIT; retain the MIT notice | >=3.8 / match the upstream per-version ABI wheel table | [CPU and CUDA for matching PyTorch extension build](https://github.com/rusty1s/pytorch_sparse#installation) | FAIL | NOT_RUN (Installation failed) | Gram | Adapt COO indices and values for sparse candidates |
| [torch.sparse](https://pypi.org/pypi/torch/json) 2.15.0 (2026-10-28) | BSD-3-Clause; retain BSD notices and conditions | >=3.11 / ships with PyTorch | [CPU and CUDA support depends on operation and layout](https://docs.pytorch.org/docs/stable/sparse.html) | PASS | PASS 2.15.0+cpu; 0.0295295 s; max absolute difference 0 | Gram | Adapt candidate COO/CSR storage and sparse-dense multiply |
| [cupy](https://pypi.org/pypi/cupy/json) 14.2.0 (2026-08-20) | MIT; retain the MIT notice | >=3.10 / no torch requirement in metadata | [GPU array library; CUDA and separate ROCm packages](https://docs.cupy.dev/en/stable/install.html) | FAIL | NOT_RUN (CUDA-only candidate in this CPU check) | Gram, factorization/solve, top-k | Use DLPack and synchronize the CUDA stream |
| [opt_einsum](https://pypi.org/pypi/opt-einsum/json) 3.4.0 (2024-09-26) | MIT; retain the MIT notice | >=3.8 / no torch requirement in metadata | [CPU or CUDA through the chosen tensor backend](https://docs.pytorch.org/docs/stable/backends.html#module-torch.backends.opt_einsum) | PASS | PASS 3.4.0; 0.0083527 s; max absolute difference 0 | Gram, sensitivity/reductions | Supply torch operands and dispatch contraction order |

## Installation and smoke errors

**torch.compile — smoke**

```text
Timed out after 90 seconds
```

**triton — install**

```text
ERROR: Could not find a version that satisfies the requirement triton (from versions: none)
ERROR: No matching distribution found for triton
```

**pykeops — smoke**

```text
ModuleNotFoundError: No module named 'fcntl'
```

**torch_sparse — install**

```text
error: subprocess-exited-with-error
ModuleNotFoundError: No module named 'torch'
ERROR: Failed to build 'torch-sparse' when getting requirements to build wheel
```

**cupy — install**

```text
error: subprocess-exited-with-error
ERROR: CUDA could not be found on your system.
ERROR: Failed to build 'cupy' when getting requirements to build wheel
```

The repository licence is [MIT](../../LICENSE). The table describes the main package licence;
its dependency licences remain separate. [MIT text](https://opensource.org/license/mit)
and [PyTorch terms](https://github.com/pytorch/pytorch/blob/main/LICENSE).
