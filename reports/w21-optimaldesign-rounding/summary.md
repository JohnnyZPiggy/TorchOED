# Frozen OptimalDesign efficient-rounding references

First dispatch 46269729679, source `6205f2d4d6047dc9ac18946c0ac10eb9fc670c7b`, used the Issue's wrong-signature `od_PUK(w, n)` call: all 20 rows NOT_RUN, verbatim error `Fx must be a matrix of real numbers.`

The Architect-authorized corrected dispatch [46275190093](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/46275190093), source `3c44ea490c6c48b47bd4433dddabb43ef393d1f4`, used `set.seed(20261129)` and exactly `od_PUK(matrix(1, length(w), 1), n * w, echo = FALSE)`. R 4.5.2, OptimalDesign 1.0.1, Python 3.14.6; exact sessionInfo committed. Frozen inputs and run.py logic unchanged; exactly one new dispatch, no further dispatch or substituted call.

Corrected calls: 0 PASS, 0 FAIL, 20 NOT_RUN. Verbatim error: `The number m=ncol(Fx) of model parameters must be at least 2. The case of m=1 is an (often trivial) problem of LP or ILP.` R returned no counts, so epsilon, support/sum checks and count equality remain NOT_RUN (null). Independent Fraction rule versus exhaustive maximum: 20 PASS, 0 FAIL. External comparison remains blocked on an Architect decision.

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

Reproduction: `python reports/w21-optimaldesign-rounding/run.py`; 0 PASS, 0 FAIL, 20 NOT_RUN, wall 0.073593 s. A second local scoring run reproduces results.json byte-identically; no R is invoked by this command.
