# Frozen OptimalDesign efficient-rounding references

One R run [46269729679](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/46269729679), source `6205f2d4d6047dc9ac18946c0ac10eb9fc670c7b`; R 4.5.2, OptimalDesign 1.0.1, local Python 3.14.6. Exact package versions are in `sessionInfo.txt`. Inputs were frozen once as float64 repr of the Issue's rationals; no changed calls, substitutions or R reruns after observing results.

All 20 prescribed `od_PUK(w, n)` calls are **NOT_RUN**, error verbatim: `Fx must be a matrix of real numbers.` R returned no counts, so R epsilon, support/sum checks and count equality are NOT_RUN (null in results.json): 0 PASS, 0 FAIL, 20 NOT_RUN. The separate exact Fraction rule agrees with the exhaustive maximum on all 20 cases: 20 PASS, 0 FAIL.

Captured source: `function (Fx, w, echo = TRUE)`; `N <- floor(sum(w) + sqrt(.Machine$double.eps))`; `w.supp <- w[supp] + sqrt(.Machine$double.eps) * runif(n.supp)`; `w.temp <- ceiling(w.supp * (1 - n.supp/2/N))`; decrement uses `i.max <- which.max((w.temp - 1)/w.supp)`, increment uses `i.min <- which.min(w.temp/w.supp)`. These are the multiplier and selection expressions in `od_PUK_source.txt`; the source adds the shown random perturbation before either selection. No R equivalence claim is made.

| Case | n | Fraction rule counts | Rule epsilon = exhaustive maximum | R counts / epsilon / count equality |
|---|---:|---|---|---|
| R1 | 3 | (1,1,1) | 1 | NOT_RUN |
| R1 | 4 | (2,1,1) | 3/4 | NOT_RUN |
| R1 | 5 | (1,2,2) | 3/5 | NOT_RUN |
| R1 | 10 | (4,3,3) | 9/10 | NOT_RUN |
| R2 | 3 | (1,1,1) | 2/3 | NOT_RUN |
| R2 | 4 | (1,2,1) | 1 | NOT_RUN |
| R2 | 5 | (2,2,1) | 4/5 | NOT_RUN |
| R2 | 10 | (2,5,3) | 4/5 | NOT_RUN |
| R3 | 3 | (1,1,1) | 7/12 | NOT_RUN |
| R3 | 5 | (1,2,2) | 7/10 | NOT_RUN |
| R3 | 8 | (2,2,4) | 7/8 | NOT_RUN |
| R3 | 20 | (3,6,11) | 77/80 | NOT_RUN |
| R4 | 4 | (1,1,1,1) | 1/2 | NOT_RUN |
| R4 | 6 | (1,1,2,2) | 2/3 | NOT_RUN |
| R4 | 9 | (1,1,3,4) | 20/27 | NOT_RUN |
| R4 | 25 | (2,4,7,12) | 14/15 | NOT_RUN |
| R5 | 3 | (0,1,0,1,1) | 2/3 | NOT_RUN |
| R5 | 4 | (0,1,0,1,2) | 3/4 | NOT_RUN |
| R5 | 7 | (0,2,0,2,3) | 6/7 | NOT_RUN |
| R5 | 11 | (0,2,0,4,5) | 10/11 | NOT_RUN |

Reproduction: `python reports/w21-optimaldesign-rounding/run.py`; 0 PASS, 0 FAIL, 20 NOT_RUN, wall 0.072198 s. A second local scoring run reproduces results.json byte-identically; no R is invoked by this command.
