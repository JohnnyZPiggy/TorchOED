# P12 entry — differentiable optimization reuse assessment

Environment: AMD Ryzen 7 4800H; Windows-11-10.0.26300-SP0; Python 3.14.6; torch 2.15.0+cpu; main `14a946afcf7262865283fdb55a00aa0dc5e96aad`.
Total isolated-check time: 123.254 s.

Command from the repository root:

```text
python reports/p12-reuse/check.py --out scratch/reuse-final.json --cpu "AMD Ryzen 7 4800H" --main-sha 14a946afcf7262865283fdb55a00aa0dc5e96aad
```

Three rows (1, θx) use x = (−1, 0, 1), θ = 1 and entropy coefficient 0.1.
The reference iterates the damped sensitivity/softmax fixed point to 1e-14 and takes a central
difference of the fitted log determinant with step 1e-6. Reference derivative: 2.0000000000184.
The torch.func, implicit and cone checks use symmetry to reduce to total endpoint weight and preserve
the exact log-determinant and entropy objective. All times are single CPU smoke observations.

| Candidate and PyPI release | Licence | Python / torch | Isolated install | CPU smoke | Numerical backend | Wrapper |
|---|---|---|---|---|---|---|
| [torch.func](https://pypi.org/pypi/torch/json) 2.15.0 (2026-10-28) | BSD-3-Clause | >=3.11 / Torch 2.x, built in | PASS | PASS 2.15.0+cpu: dθ 2; absolute FD error 1.83529e-11; 7.76653 s | [PyTorch only](https://docs.pytorch.org/docs/stable/func.api.html) | Wrap the unrolled fixed-point solver and use jacrev/vjp/linearize |
| [torchopt](https://pypi.org/pypi/torchopt/json) 0.7.3 (2023-11-10) | Apache-2.0 | >=3.8 / torch >=1.13 | PASS | PASS 0.7.3: dθ 2; absolute FD error 1.83529e-11; 5.70098 s | [Torch and TorchOpt extension; no external cone solver](https://torchopt.readthedocs.io/en/latest/api/api.html#implicit-differentiation) | Supply a stationarity residual and a root solver |
| [theseus-ai](https://pypi.org/pypi/theseus-ai/json) 0.2.3 (2025-02-10) | MIT | >=3.8 / See distribution requirement | FAIL | NOT_RUN (Installation failed) | [Torch dense solvers; optional sparse extension](https://github.com/facebookresearch/theseus) | Express the stationarity residual as a nonlinear least-squares layer |
| [cvxpylayers](https://pypi.org/pypi/cvxpylayers/json) 1.3.0 (2026-11-16) | Apache-2.0 | >=3.11 / torch>=2.4.0; extra == "all", torch>=2.4.0; extra == "torch" | FAIL | NOT_RUN (Installation failed) | [CVXPY model and external cone solver](https://github.com/cvxpy/cvxpylayers) | Parameterize the exponential-cone problem as a DPP layer |
| [qpth](https://pypi.org/pypi/qpth/json) 0.0.18 (2024-09-03) | Apache-2.0 | not declared / Torch frontend; see distribution metadata | FAIL | NOT_RUN (Installation failed) | [Torch batched QP; optional CVXPY path](https://github.com/locuslab/qpth) | Wrap a QP approximation only; the benchmark objective is not a QP |
| [diffcp](https://pypi.org/pypi/diffcp/json) 1.1.9 (2026-05-20) | Apache-2.0 | >=3.10 / No Torch dependency | FAIL | NOT_RUN (Installation failed) | [NumPy/SciPy plus an external cone solver](https://github.com/cvxgrp/diffcp) | Supply sparse cone data and chain the returned solution derivative |
| [torch-implicit](https://pypi.org/pypi/torch-implicit/json) unavailable (unavailable) | — | not declared / No verified distribution | FAIL | NOT_RUN (Installation failed) | [—](https://pypi.org/project/torch-implicit/) | — |

## Recorded errors

**theseus-ai — install**

```text
error: subprocess-exited-with-error
ERROR: Failed to build 'theseus-ai' when getting requirements to build wheel
```

**cvxpylayers — install**

```text
error: subprocess-exited-with-error
ERROR: Failed building wheel for diffcp
error: failed-wheel-build-for-install
```

**qpth — install**

```text
error: subprocess-exited-with-error
error: metadata-generation-failed
```

**diffcp — install**

```text
error: subprocess-exited-with-error
ERROR: Failed building wheel for diffcp
error: failed-wheel-build-for-install
```

**torch-implicit — metadata**

```text
HTTP Error 404: Not Found
```

**torch-implicit — install**

```text
ERROR: Could not find a version that satisfies the requirement torch-implicit (from versions: none)
ERROR: No matching distribution found for torch-implicit
```
