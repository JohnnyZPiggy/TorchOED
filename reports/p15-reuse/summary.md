# P15 multi-objective OED reuse assessment

## Environment and command

Command: `.venv\Scripts\python.exe reports/p15-reuse/check.py`

- **Host / OS:** AMD Ryzen 7 4800H, Windows-11-10.0.26300-SP0 (1 Torch thread)
- **Python / Torch:** Python `3.14.6`, Torch `2.15.0+cpu`
- **Main SHA:** `bfd5bf64597e6cecfd411ce8f832424106caced8`
- Python candidates were installed into separate temporary venvs (`--without-pip`) with the host CPU Torch site-packages added via `.pth`. CRAN packages were assessed from CRAN package pages only (no R execution).

## Candidate assessment

| Candidate and release | Licence | Python / R & Torch req. | Last release | Numerical backend | Install | Reuse verdict |
|---|---|---|---|---|---|---|
| [pymoo 0.6.2](https://pypi.org/project/pymoo/) | Apache-2.0 | Python `>=3.10`; no Torch | 2026-06-28 | NumPy / SciPy / Cython | PASS | Reimplement in torch (NumPy EA, no Torch/certificates; optional external baseline) |
| [platypus-opt 1.4.1](https://pypi.org/project/platypus-opt/) | GPL-3.0 | Python `>=3.8`; no Torch | 2024-10-07 | Pure Python | PASS | Not applicable (GPL-3.0 copyleft, pure-Python EA, no Torch/certificates) |
| [paretoset 1.2.5](https://pypi.org/project/paretoset/) | MIT | Python `>=3.8`; no Torch | 2025-05-25 | NumPy / Numba | PASS | Reimplement in torch (Pareto filter only; trivial in torch with zero extra deps) |
| [desdeo 2.9.0](https://pypi.org/project/desdeo/) | MIT | Python `>=3.12,<3.14`; no Torch | 2026-11-10 | NumPy / SciPy | FAIL (`Requires-Python <3.14`) | Not applicable (interactive MCDM framework, Python `<3.14` cap, non-Torch) |
| [CRAN ICAOD 1.0.2](https://cran.r-project.org/web/packages/ICAOD/index.html) | GPL-2 \| GPL-3 | `R (>= 4.4.0)`; no Torch | 2026-02-03 | R / C++ (ICA) | NOT_RUN (CRAN metadata only) | Not applicable (R/GPL; reference for `multiple` compound criteria only) |
| [CRAN OptimalDesign 1.0.3](https://cran.r-project.org/web/packages/OptimalDesign/index.html) | GPL-3 | `R (>= 3.1.1)`; no Torch | 2025-11-29 | R / MILP / quadratic solvers | NOT_RUN (CRAN metadata only) | Not applicable (R/GPL; reference oracle only) |
| [CRAN acebayes 1.11](https://cran.r-project.org/web/packages/acebayes/index.html) | GPL-2 | `R (>= 3.5.0), lhs`; no Torch | 2025-09-23 | R / C++ (ACE) | NOT_RUN (CRAN metadata only) | Not applicable (R/GPL; reference for Bayesian/compound criteria only) |

## Internal reuse inventory

Facts from current TorchOED docstrings (`bfd5bf64`):

- `torchoed.solvers.approximate.approximate_design`: computes approximate D/A/I designs on 2D `(m, p)` or 3D `(N, m, p)` scenarios via pairwise/away FW, multiplicative, mirror, or PDHG and returns weights, public criterion value, efficiency bound, and iterations (with optional §189/§190 safe screening).
- `torchoed.criteria.kiefer.kiefer_certificate`: evaluates the §184 Kiefer $\Phi_q$ certificate ($q \le 0$, $q=0$ D, $q=-1$ A) returning `value <= V <= upper` and `efficiency_bound <= value / V` for finite candidates.
- `torchoed.solvers.kiefer.kiefer_design`: optimizes Kiefer $\Phi_q$ ($q < 0$) approximate designs via multiplicative (§188, §191) or away-step FW (§200) in float64 and returns the §184 `efficiency_bound = S / max_i d_i`.
- `torchoed.solvers.e_optimal.e_optimal_design`: optimizes E-optimal approximate designs via §177 fixed-step, §183(a) adaptive, or §183(b) entropic mirror-prox and returns primal/dual bounds `value <= V <= upper`, `efficiency_bound = L / U`, and dual matrix `E`.
- `torchoed.solvers.maximin.maximin_design`: optimizes finite-scenario common-weight D/A/I maximin designs via §163–§164 smoothed away-step FW or §180–§181 mirror-prox (D only) and returns the §161 enclosed certificate and dual weights `lam`.
- `torchoed.certificates.screening.{screen_d, screen_maximin, screen_kiefer}`: return boolean masks of candidates certified zero in every D-optimal (§189(a)), maximin D-optimal (§189(b)), or Kiefer $\Phi_q$-optimal (§193(c)–(e)) design with relative margin $1 - 10^{-9}$.

## Exact D–A Pareto-front smoke

Quadratic regression $f(x) = (1, x, x^2)$ on $\{-1, 0, 1\}$ with symmetric weights $\xi_w = (w, 1 - 2w, w)$, $w \in [10^{-6}, \frac{1}{2} - 10^{-6}]$:

- $w_D = 1/3 = 0.3333333333333333$, $\det M(w_D) = 0.14814814814814814$.
- $w_A$ ($10^6$-point grid): `0.24999975000075003` ($\operatorname{tr} M^{-1} = 8.000000000008$).
- $w_A$ (golden-section to $10^{-14}$): `0.25000000263417754` ($\operatorname{tr} M^{-1} = 8.0$).
- Oracle Pareto front ($10^5$-point uniform $w$-grid, filtered in torch): `16,667` non-dominated points, $w \in [0.25000250001500013, 0.333333]$ (A-endpoint $(\mathrm{eff}_D, \mathrm{eff}_A) = (0.9449439372006807, 0.9999999998999987)$; D-endpoint $(0.999999999999, 0.8888897777760002)$).

| Method | Algorithm (pop 40, 100 gen, seed 0) | Non-dominated points | Hypervolume w.r.t. `(0, 0)` | HV gap to oracle | Wall time (s) |
|---|---|---:|---:|---:|---:|
| Torch float64 oracle | $10^5$-point grid + torch Pareto filter | 16,667 | `0.9989345883324086` | `0.0` | `1.337` |
| `pymoo` 0.6.2 | `NSGA2(pop_size=40, n_gen=100, seed=0)` | 40 | `0.9988613209797781` | `7.3267e-05` | `0.582` |
| `platypus-opt` 1.4.1 | `NSGAII(population_size=40, nfe=4000, seed=0)` | 40 | `0.9988693123945167` | `6.5276e-05` | `2.176` |
| `paretoset` 1.2.5 | NOT_RUN (Pareto filter only, no EA optimizer) | — | — | — | — |
| `desdeo` 2.9.0 | NOT_RUN (install FAIL on Python 3.14.6: `Requires-Python <3.14`) | — | — | — | — |

## Published baselines named in candidates' documentation

- **NSGA-II / NSGA-III / MOEA/D** (evolutionary multi-objective optimization): [Deb et al., IEEE TEVC 2002](https://ieeexplore.ieee.org/document/996017) · [pymoo documentation](https://pymoo.org/) · [Platypus documentation](https://platypus.readthedocs.io/)
- **Interactive MCDM / NIMBUS / reference-point methods**: [DESDEO documentation](https://desdeo.readthedocs.io/)
- **Compound and multiple-objective optimal designs (e.g. D/A/c compound efficiency, Cook & Wong equivalence)**: [ICAOD CRAN manual (`multiple`)](https://cran.r-project.org/web/packages/ICAOD/index.html) · [Cook & Wong (1994), JASA](https://www.tandfonline.com/doi/abs/10.1080/01621459.1994.10476832)
- **Exact and approximate multi-criterion / constrained optimal designs**: [OptimalDesign CRAN manual](https://cran.r-project.org/web/packages/OptimalDesign/index.html)
- **Approximate Coordinate Exchange for Bayesian / compound utility designs**: [Overstall & Woods (2017), Technometrics](https://www.tandfonline.com/doi/abs/10.1080/00401706.2016.1251495) · [acebayes CRAN manual](https://cran.r-project.org/web/packages/acebayes/index.html)
