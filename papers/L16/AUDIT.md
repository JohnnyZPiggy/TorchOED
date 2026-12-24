# L16 Literature and Novelty Audit

## Search log

| Date | Query / scope | Databases / venues | Notes |
|---|---|---|---|
| 2026-12-23 | First-order / Frank–Wolfe / MVEE algorithms for D-optimal design (`Ahipasaoglu Sun Todd 2008`, `Todd Yildirim 2007`, `Todd 2016`, `Lacoste-Julien Jaggi 2015`) | T&F OMS, Elsevier DAM, SIAM, NeurIPS/arXiv | Verified DOIs / arXiv ID |
| 2026-12-23 | Multiplicative, exchange, and optimal-design algorithms (`Silvey Titterington Torsney 1978`, `Yu 2010`, `Yang Biedermann Tang 2013`, `Harman Filova Richtarik 2020`) | T&F, IMS Annals, JASA | Verified DOIs |
| 2026-12-23 | Convex / SOCP / MISOCP formulations (`Sagnol 2011`, `Sagnol Harman 2015`, `Joshi Boyd 2009`) | Elsevier JSPI, IMS Annals, IEEE TSP | Verified DOIs |
| 2026-12-23 | Safe screening and coresets (`Harman Pronzato 2007`, `Pronzato 2013`, `Bachem Lucic Krause 2017`) | Elsevier SPL, arXiv | Verified DOIs / arXiv ID |
| 2026-12-23 | GPU / large-scale optimal design, sensor placement, and data-selection/coreset systems (`CRAIG`, `GRAD-MATCH`) | ICML / PMLR, arXiv, web search | Verified PMLR volumes, pages, and arXiv IDs; no verified GPU-specific optimal-design or sensor-placement works were found, and CRAIG / GRAD-MATCH are data-selection methods without GPU-specific algorithms |

## Verified closest works (15)

1. **Ahipasaoglu, Sun & Todd (2008)** — *Optim. Methods Softw.* 23(1):5–19, `10.1080/10556780701589669`. Proves linear convergence of a modified Frank–Wolfe algorithm with away steps for minimum-volume enclosing ellipsoids (dual of D-optimal design). CPU-oriented algorithmic analysis; no GPU phase-split or maximin certificates.
2. **Todd & Yıldırım (2007)** — *Discrete Appl. Math.* 155(13):1731–1744, `10.1016/j.dam.2007.02.013`. Analyzes Khachiyan's algorithm with away steps and initialization for minimum-volume enclosing ellipsoids.
3. **Todd (2016)** — *Minimum-Volume Ellipsoids: Theory and Algorithms*, MOS-SIAM Series on Optimization 23, `10.1137/1.9781611974386`. Comprehensive treatment of first-order algorithms (FW, away-step, rank-one updates) and rounding/screening for D-optimality.
4. **Lacoste-Julien & Jaggi (2015)** — *NeurIPS 28*, `arXiv:1511.05932`. Proves global linear convergence of away-step, pairwise, and fully-corrective Frank–Wolfe variants via geometric condition numbers.
5. **Silvey, Titterington & Torsney (1978)** — *Commun. Stat. Theory Methods* 7(14):1379–1389, `10.1080/03610927808827719`. Classical multiplicative algorithm for optimal designs on a finite design space.
6. **Yu (2010)** — *Ann. Stat.* 38(3):1593–1606, `10.1214/09-AOS761`. Proves monotonic convergence of a general class of multiplicative algorithms for optimal designs.
7. **Yang, Biedermann & Tang (2013)** — *J. Amer. Statist. Assoc.* 108(504):1411–1420, `10.1080/01621459.2013.806268`. General and efficient alternating/support-exchange algorithm for optimal designs in nonlinear models; does not target `m = 10^6` GPU implementations.
8. **Harman, Filová & Richtárik (2020)** — *J. Amer. Statist. Assoc.* 115(529):348–361, `10.1080/01621459.2018.1546588`. Randomized exchange algorithm (`REX`) for computing optimal approximate designs on large candidate sets (CPU R package `OptimalDesign`).
9. **Sagnol (2011)** — *J. Statist. Plann. Inference* 141(5):1684–1708, `10.1016/j.jspi.2010.11.031`. Reduces optimal design of multiresponse experiments (including A/D/c) to second-order cone programming (SOCP); interior-point SOCP scales poorly at `m = 10^6` relative to first-order FW/active-set scans.
10. **Sagnol & Harman (2015)** — *Ann. Stat.* 43(5):2198–2224, `10.1214/15-AOS1339`. Exact D-optimal designs via mixed-integer SOCP; exact discrete problem, not million-candidate GPU approximate/maximin design.
11. **Joshi & Boyd (2009)** — *IEEE Trans. Signal Process.* 57(2):451–462, `10.1109/TSP.2008.2007095`. Convex relaxation for sensor selection maximizing log-determinant information, solved by Newton/interior-point methods on moderate `m`.
12. **Harman & Pronzato (2007)** — *Statist. Probab. Lett.* 77(1):90–94, `10.1016/j.spl.2006.05.014`. Safe elimination of non-optimal support points in D-optimal design algorithms.
13. **Bachem, Lucic & Krause (2017)** — `arXiv:1703.06476`. Practical coreset constructions via importance sampling and sensitivity scores for scalable ML; distinct from exact-equivalence-theorem certified optimal design.
14. **Mirzasoleiman, Bilmes & Leskovec (2020)** — *ICML 2020*, PMLR 119:6950–6960, `arXiv:1906.01827` (CRAIG). Selects a weighted coreset that approximates the full gradient via submodular maximization; incremental gradient methods on it converge at the full-data rate for convex problems, with reported speedups of up to 6× (logistic regression) and 3× (deep networks). No OED optimality certificates or GPU-specific algorithm.
15. **Killamsetty, Sivasubramanian, Ramakrishnan, De & Iyer (2021)** — *ICML 2021*, PMLR 139:5464–5474, `arXiv:2103.00123` (GRAD-MATCH). Data subset selection by gradient matching with orthogonal matching pursuit, with convergence guarantees for efficient deep model training. No float64 design optimality certificates or GPU-specific algorithm.

### NOT_VERIFIED
None.

## Claim-by-claim verdict table

| Claim | Closest prior work | Verdict | Rationale |
|---|---|---|---|
| **H1:** Certified approximate and maximin designs at `m = 10^6` on commodity GPUs with float64 certificates | Harman et al. (2020), Todd (2016), Ahipasaoglu et al. (2008), Sagnol (2011) | **PARTIAL** | First-order FW/away-step and exchange algorithms are well established for approximate D/A designs on CPU. Scaling is evidenced separately by host: on CPU, S1-A3 reaches `m = 10^6` in `49.1 s` with the §304 lazy scan (PR #2168); on T4 GPU, active-set maximin at `m = 10^6` finishes in `34.64 s` D / `109.06 s` A vs same-host CPU `47.76 s` / `136.54 s` (PR #2072). §310/§311 covers the lazy skip test, while rounding-certified maximin efficiency ratios are proved by §315 for D (PR #2200) and §317 for A (PR #2231, `356141db`). |
| **H2:** Where GPU helps and where it loses (CUDA A slowdown, sub-solve split; negatives kept) | Joshi & Boyd (2009), Yang et al. (2013), Todd (2016), Mirzasoleiman et al. (2020), Killamsetty et al. (2021) | **PLAUSIBLY NEW** | No verified GPU-specific optimal-design or sensor-placement works were found in the search above; data-selection/coreset papers (CRAIG, GRAD-MATCH) are data-selection methods without GPU-specific algorithms or certified OED objectives, and published OED solver papers emphasize CPU speedups or asymptotic rates. A same-host CUDA-vs-CPU phase-split benchmark showing where CUDA wins (S1-M2 D `screen=True`: `12.781 s` CUDA vs `28.870 s` 1-thread CPU, `reports/s1-certified-lazy-gpu/summary.md`) and loses (S1-M2 A: `82.685 s` CUDA vs `55.072 s` 1-thread CPU; PR #2229 `0611b51a` phase split: A locals `59.428 s` CUDA [71.6% of `83.026 s` wall] vs `44.408 s` CPU) appears absent from the cited OED and coreset/data-selection literature. Separately, within CUDA D, `screen=True/False` is `0.669×` (#2204), and `away` D `f32/f64` wall ratio is `1.290–1.991×` (slower) on T4 (#1993). |
| **H3:** Reproducible frozen benchmark (S1) with same-host baselines | Harman et al. (2020), Bachem et al. (2017) | **PARTIAL** | Benchmark suites exist in ML/coresets and OED papers include standard test problems, though frozen hash-verified Linux x86-64 solver-level suites targeting both CPU and commodity GPU scaling in OED are uncommon. |

## Gap statement (≤ 10 lines)

Classical large-scale optimal design algorithms (Ahipasaoglu–Sun–Todd 2008; Todd 2016; Yu 2010; Harman–Filová–Richtárik 2020) and convex/SOCP formulations (Sagnol 2011; Joshi–Boyd 2009) focus on CPU solvers and asymptotic convergence or exactness.
L16 targets a narrower systems-and-certification gap: solving approximate and finite-scenario standardized maximin D/A designs at `m = 10^6` candidates in pure PyTorch on commodity GPUs (T4) and CPU with float64 lazy-skip and rounding certificates (§304, §310/§311, §315, §317).
Crucially, the empirical evidence is *not* uniformly favorable to GPUs: on S1-M2 D (`reports/s1-certified-lazy-gpu/summary.md`, #2204), CUDA `screen=True` is faster than 1-thread CPU (`12.781 s` vs `28.870 s`, with `screen=True/False` at `0.669×` CUDA vs `0.754×` CPU), whereas phase-split profiling (PR #2229 `0611b51a`) shows that maximin A on S1-M2 is dominated by small per-scenario local solves (`59.428 s` CUDA [71.6% of `83.026 s`] vs `44.408 s` 1-thread CPU), and `away` D `f32/f64` wall ratio is `1.290–1.991×` (slower) on T4 (#1993).
The frozen S1 benchmark (`benchmarks/s1/`) records these positive and negative regimes on a reproducible footing.
