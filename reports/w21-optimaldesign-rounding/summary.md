# Frozen OptimalDesign efficient-rounding references

Third and final authorized dispatch: run [46279975355](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/46279975355), source `26999a919afb5b4570290d887c8927f1e239f2d7`, R 4.5.2, OptimalDesign 1.0.1, Python 3.14.6. Call `od_PUK(cbind(1, seq_along(w)), n * w, echo = FALSE)`, seed 20261129. Frozen weights and run.py unchanged; no new R dispatch this run.

Earlier dispatch 46269729679 called `od_PUK(w, n)`: 20 NOT_RUN, verbatim error `Fx must be a matrix of real numbers.` Earlier corrected dispatch 46275190093 called `od_PUK(matrix(1, length(w), 1), n * w, echo = FALSE)`: 20 NOT_RUN, verbatim error `The number m=ncol(Fx) of model parameters must be at least 2. The case of m=1 is an (often trivial) problem of LP or ILP.` Both were Architect-prescribed calls corrected by binding review.

R checks: **20 PASS, 0 FAIL, 0 NOT_RUN**. Every count vector sums to n, is positive exactly on support, and attains the exact brute-force maximum epsilon. Independent Fraction rule: 20 PASS, 0 FAIL. Count equality is informational because R perturbs ties.

Captured source: `function (Fx, w, echo = TRUE)`; `N <- floor(sum(w) + sqrt(.Machine$double.eps))`; `w.supp <- w[supp] + sqrt(.Machine$double.eps) * runif(n.supp)`; `w.temp <- ceiling(w.supp * (1 - n.supp/2/N))`; decrement uses `i.max <- which.max((w.temp - 1)/w.supp)`, increment uses `i.min <- which.min(w.temp/w.supp)`. These are the multiplier and selection expressions in `od_PUK_source.txt`; the source adds the shown random perturbation before either selection. No R equivalence claim is made.

| Case | n | Fraction rule counts | Maximum epsilon | R counts | R epsilon | Counts equal | Check |
|---|---:|---|---|---|---|---|---|
| R1 | 3 | [1, 1, 1] | 1 | [1, 1, 1] | 1 | True | PASS |
| R1 | 4 | [2, 1, 1] | 3/4 | [1, 1, 2] | 3/4 | False | PASS |
| R1 | 5 | [1, 2, 2] | 3/5 | [1, 2, 2] | 3/5 | True | PASS |
| R1 | 10 | [4, 3, 3] | 9/10 | [3, 4, 3] | 9/10 | False | PASS |
| R2 | 3 | [1, 1, 1] | 2/3 | [1, 1, 1] | 2/3 | True | PASS |
| R2 | 4 | [1, 2, 1] | 1 | [1, 2, 1] | 1 | True | PASS |
| R2 | 5 | [2, 2, 1] | 4/5 | [1, 2, 2] | 4/5 | False | PASS |
| R2 | 10 | [2, 5, 3] | 4/5 | [3, 5, 2] | 4/5 | False | PASS |
| R3 | 3 | [1, 1, 1] | 7/12 | [1, 1, 1] | 7/12 | True | PASS |
| R3 | 5 | [1, 2, 2] | 7/10 | [1, 2, 2] | 7/10 | True | PASS |
| R3 | 8 | [2, 2, 4] | 7/8 | [2, 2, 4] | 7/8 | True | PASS |
| R3 | 20 | [3, 6, 11] | 77/80 | [3, 6, 11] | 77/80 | True | PASS |
| R4 | 4 | [1, 1, 1, 1] | 1/2 | [1, 1, 1, 1] | 1/2 | True | PASS |
| R4 | 6 | [1, 1, 2, 2] | 2/3 | [1, 1, 2, 2] | 2/3 | True | PASS |
| R4 | 9 | [1, 1, 3, 4] | 20/27 | [1, 2, 2, 4] | 20/27 | False | PASS |
| R4 | 25 | [2, 4, 7, 12] | 14/15 | [2, 4, 7, 12] | 14/15 | True | PASS |
| R5 | 3 | [0, 1, 0, 1, 1] | 2/3 | [0, 1, 0, 1, 1] | 2/3 | True | PASS |
| R5 | 4 | [0, 1, 0, 1, 2] | 3/4 | [0, 1, 0, 1, 2] | 3/4 | True | PASS |
| R5 | 7 | [0, 2, 0, 2, 3] | 6/7 | [0, 2, 0, 2, 3] | 6/7 | True | PASS |
| R5 | 11 | [0, 2, 0, 4, 5] | 10/11 | [0, 2, 0, 4, 5] | 10/11 | True | PASS |

Reproduction: `../.sae-676-20261129/scratch/test-venv/Scripts/python.exe reports/w21-optimaldesign-rounding/run.py`; 20 PASS, 0 FAIL, 0 NOT_RUN; wall 0.073219 s. Second execution reproduced results.json byte-identically. No TorchOED code or R rerun.
