# Frozen warm/cold replicated D comparison (#746)

Status: **BLOCKED**. Process-tree stop at 2026-12-02T08:17:23.688424+00:00; total experiment wall 1486.871s, under1500s. 7/15 pairs completed:14 completed path results,1 interrupted call,15 NOT_RUN paths. The 25-minute total experiment budget stopped this single run; completed observations are retained and no case was rerun. PASS below means execution/rescoring completed, not a global or local convergence proof.

## Protocol and environment

CPU float64, one torch/OMP/MKL/OpenBLAS thread; seeds0–4. Same repeated-event feasible set, n=m. Cold randperm preparation was outside timing. Warm time includes approximate_design(D,tol=1e-9,max_iter=10000) plus round_and_polish; both searches use max_iter100, tile64, max_elements1000000. One untimed parent warm-up/path used the accepted n=6 oracle. Timed calls ran in separate fresh worker processes; interpreter import and input/permutation construction were outside timers. Cold-first for even seeds, warm-first for odd seeds. A Windows process-tree guard enforced the total budget.

Executed source: `43fe58b18d42f48683e2bf34d770b092962161a2`; executed adapter: `e29fd2259b0c76731e8f005b723f7c02d2f32f9a`. Timeout-cleanup adapter commit: `e4a79f331724859d225694b05236b86daceac4a1`. Raw JSON records platform, CPU model, Python/torch versions and load samples before each pair. No historical-host comparison. The final adapter includes a timeout process-tree cleanup correction; it changes no arithmetic/input/timing boundaries.

## Observations

Common certificate = p/(n max fᵢᵀS⁻¹fᵢ), freshly rescored with Cholesky. For quadratic grids only, achieved efficiency uses the existing det(M*)=4/27 optimum; random achieved efficiency is not inferred. Reuse #789 correctness/default benchmark evidence; no additional test suite or default benchmark rerun.

| Family | Completed pairs | Median cold s | Median warm setup-inclusive s | Warm/cold | Cold common bound range | Warm common bound range |
|---|---:|---:|---:|---:|---|---|
| grid21 | 5/5 | 5.6141627 | 0.2611934 | 0.0465240168 | 1–1 | 1–1 |
| grid101 | 2/5 | 631.896785 | 4.36189685 | 0.00690286286 | 0.98019802–0.98019802 | 0.98019802–0.98019802 |
| random40 | 0/5 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |

Partial coverage is not a complete15-pair comparison. Numerical-inconclusive results are reported with actual outputs, not promoted to optimality. The quadratic efficiency and common lower bound measure different things. No parameter or tolerance was changed after observing results.

## Per-case raw observations

| Family / seed | Path | Status / search stop | Seconds | Approx iterations | Input beta | Swaps | logdet(S) | Common bound | Achieved efficiency | Warm chain |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grid21 / 0 | cold | PASS / LOCAL_1_SWAP_NUMERICAL | 5.6141627 | — | — | 18 | 7.224024808 | 1 | 1 | — |
| grid21 / 0 | warm | PASS / LOCAL_1_SWAP_NUMERICAL | 0.2364426 | 0 | 1 | 0 | 7.224024808 | 1 | 1 | 1 |
| grid21 / 1 | cold | PASS / LOCAL_1_SWAP_NUMERICAL | 6.8471687 | — | — | 18 | 7.224024808 | 1 | 1 | — |
| grid21 / 1 | warm | PASS / LOCAL_1_SWAP_NUMERICAL | 0.2611934 | 0 | 1 | 0 | 7.224024808 | 1 | 1 | 1 |
| grid21 / 2 | cold | PASS / LOCAL_1_SWAP_NUMERICAL | 5.5895807 | — | — | 18 | 7.224024808 | 1 | 1 | — |
| grid21 / 2 | warm | PASS / LOCAL_1_SWAP_NUMERICAL | 0.2164603 | 0 | 1 | 0 | 7.224024808 | 1 | 1 | 1 |
| grid21 / 3 | cold | PASS / LOCAL_1_SWAP_NUMERICAL | 5.2616563 | — | — | 18 | 7.224024808 | 1 | 1 | — |
| grid21 / 3 | warm | PASS / LOCAL_1_SWAP_NUMERICAL | 0.2613536 | 0 | 1 | 0 | 7.224024808 | 1 | 1 | 1 |
| grid21 / 4 | cold | PASS / LOCAL_1_SWAP_NUMERICAL | 5.7248266 | — | — | 18 | 7.224024808 | 1 | 1 | — |
| grid21 / 4 | warm | PASS / LOCAL_1_SWAP_NUMERICAL | 0.2712403 | 0 | 1 | 0 | 7.224024808 | 1 | 1 | 1 |
| grid101 / 0 | cold | PASS / NUMERICAL_INCONCLUSIVE | 647.9488875 | — | — | 98 | 11.93552297 | 0.9801980198 | 0.9999013136 | — |
| grid101 / 0 | warm | PASS / NUMERICAL_INCONCLUSIVE | 4.3612121 | 0 | 1 | 0 | 11.93552297 | 0.9801980198 | 0.9999013136 | 0.9801980198 |
| grid101 / 1 | cold | PASS / NUMERICAL_INCONCLUSIVE | 615.8446834 | — | — | 98 | 11.93552297 | 0.9801980198 | 0.9999013136 | — |
| grid101 / 1 | warm | PASS / NUMERICAL_INCONCLUSIVE | 4.3625816 | 0 | 1 | 0 | 11.93552297 | 0.9801980198 | 0.9999013136 | 0.9801980198 |
| grid101 / 2 | cold | BLOCKED | — | — | — | — | — | — | — | — |
| grid101 / 2 | warm | NOT_RUN | — | — | — | — | — | — | — | — |
| grid101 / 3 | cold | NOT_RUN | — | — | — | — | — | — | — | — |
| grid101 / 3 | warm | NOT_RUN | — | — | — | — | — | — | — | — |
| grid101 / 4 | cold | NOT_RUN | — | — | — | — | — | — | — | — |
| grid101 / 4 | warm | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 0 | cold | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 0 | warm | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 1 | cold | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 1 | warm | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 2 | cold | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 2 | warm | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 3 | cold | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 3 | warm | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 4 | cold | NOT_RUN | — | — | — | — | — | — | — | — |
| random40 / 4 | warm | NOT_RUN | — | — | — | — | — | — | — | — |

Raw final IDs and all execution errors/statuses are retained in results.json. Unfinished calls have no fabricated IDs, timing or certificates. The single-call samples do not estimate timing variance. No GPU was used for this experiment.

## Reproduction

`PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python reports/w21-round-polish/experiment.py` (use the equivalent environment-variable syntax on Windows). The adapter stops after the total25-minute budget, preserving completed per-path results.

_Generated by [Codex](https://openai.com/codex/)_
