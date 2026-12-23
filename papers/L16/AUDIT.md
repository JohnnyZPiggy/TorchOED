# L16 Literature and Novelty Audit

## Search log

| Date | Query / scope | Databases / venues | Notes |
|---|---|---|---|
| 2026-12-23 | First-order / Frank–Wolfe / MVEE algorithms for D-optimal design (`Ahipasaoglu Sun Todd 2008`, `Todd Yildirim 2007`, `Todd 2016`, `Lacoste-Julien Jaggi 2015`) | T&F OMS, Elsevier DAM, SIAM, NeurIPS/arXiv | Verified DOIs / arXiv ID |
| 2026-12-23 | Multiplicative, exchange, and optimal-design algorithms (`Silvey Titterington Torsney 1978`, `Yu 2010`, `Yang Biedermann Tang 2013`, `Harman Filova Richtarik 2020`) | T&F, IMS Annals, JASA | Verified DOIs |
| 2026-12-23 | Convex / SOCP / MISOCP formulations (`Sagnol 2011`, `Sagnol Harman 2015`, `Joshi Boyd 2009`) | Elsevier JSPI, IMS Annals, IEEE TSP | Verified DOIs |
| 2026-12-23 | Safe screening and coresets (`Harman Pronzato 2007`, `Pronzato 2013`, `Bachem Lucic Krause 2017`) | Elsevier SPL, arXiv | Verified DOIs / arXiv ID |

## Verified closest works (13)

1. **Ahipasaoglu, Sun & Todd (2008)** — *Optim. Methods Softw.* 23(1):5–19, `10.1080/10556780701589669`. Proves linear convergence of a modified Frank–Wolfe algorithm with away steps for minimum-volume enclosing ellipsoids (dual of D-optimal design). CPU-oriented algorithmic analysis; no GPU phase-split or maximin certificates.
2. **Todd & Yıldırım (2007)** — *Discrete Appl. Math.* 155(13):1731–1744, `10.1016/j.dam.2007.02.013`. Analyzes Khachiyan's algorithm with away steps and initialization for minimum-volume enclosing ellipsoids.
3. **Todd (2016)** — *Minimum-Volume Ellipsoids: Theory and Algorithms*, MOS-SIAM Series on Optimization 23, `10.1137/1.9781611974386`. Comprehensive treatment of first-order algorithms (FW, away-step, rank-one updates) and rounding/screening for D-optimality.
4. **Lacoste-Julien & Jaggi (2015)** — *NeurIPS 28*, `arXiv:1511.05932`. Proves global linear convergence of away-step, pairwise, and fully-corrective Frank–Wolfe variants via geometric condition numbers.
5. **Silvey, Titterington & Torsney (1978)** — *Commun. Stat. Theory Methods* 7(14):1379–1389, `10.1080/03610927808827719`. Classical multiplicative algorithm for optimal designs on a finite design space.
6. **Yu (2010)** — *Ann. Stat.* 38(3):1593–1606, `10.1214/09-AOS761`. Proves monotonic convergence of a general class of multiplicative algorithms for optimal designs.
7. **Yang, Biedermann & Tang (2013)** — *J. Amer. Statist. Assoc.* 108(504):1411–1420, `10.1080/01621459.2013.806268`. General and efficient alternating/support-exchange algorithm for optimal designs in nonlinear models; does not target `m = 10^6` GPU implementations.
8. **Harman, Filová & Richtárik (2020)** — *J. Amer. Statist. Assoc.* 115(529):348–361, `10.1080/01621459.2018.1546588`. Randomized exchange algorithm (`REX`) for computing optimal approximate designs on large candidate sets (CPU R package `OptimalDesign`).
9. **Sagnol (2011)** — *J. Statist. Plann. Inference* 141(5):1686–1708, `10.1016/j.jspi.2010.11.031`. Reduces optimal design of multiresponse experiments (including A/D/c) to second-order cone programming (SOCP); interior-point SOCP scales poorly at `m = 10^6` relative to first-order FW/active-set scans.
10. **Sagnol & Harman (2015)** — *Ann. Stat.* 43(5):2198–2224, `10.1214/15-AOS1339`. Exact D-optimal designs via mixed-integer SOCP; exact discrete problem, not million-candidate GPU approximate/maximin design.
11. **Joshi & Boyd (2009)** — *IEEE Trans. Signal Process.* 57(2):451–462, `10.1109/TSP.2008.2007095`. Convex relaxation for sensor selection maximizing log-determinant information, solved by Newton/interior-point methods on moderate `m`.
12. **Harman & Pronzato (2007)** — *Statist. Probab. Lett.* 77(1):90–94, `10.1016/j.spl.2006.05.014`. Safe elimination of non-optimal support points in D-optimal design algorithms.
13. **Bachem, Lucic & Krause (2017)** — `arXiv:1703.06476`. Practical coreset constructions via importance sampling and sensitivity scores for scalable ML; distinct from exact-equivalence-theorem certified optimal design.

### NOT_VERIFIED
None.

## Claim-by-claim verdict table

| Claim | Closest prior work | Verdict | Rationale |
|---|---|---|---|
| **H1:** Certified approximate and maximin designs at `m = 10^6` on commodity GPUs with float64 certificates | Harman et al. (2020), Todd (2016), Ahipasaoglu et al. (2008), Sagnol (2011) | **PARTIAL** | First-order FW/away-step and exchange algorithms are well established for approximate D/A designs on CPU; scaling both approximate (S1-A3, `49.1 s` with §304 lazy scan) and finite-scenario active-set maximin (S1-M2) to `m = 10^6` on T4 GPU with float64 certificates (§310/§311) is an engineering/empirical extension. |
| **H2:** Where GPU helps and where it loses (CUDA A slowdown, sub-solve split; negatives kept) | Joshi & Boyd (2009), Yang et al. (2013), Todd (2016) | **PLAUSIBLY NEW** | Published OED solver papers emphasize CPU speedups or asymptotic rates; a same-host phase-split benchmark documenting where CUDA wins (D `screen=True/False` `0.669×`, multiplicative D/A) and loses (`away` float32 `1.290–1.991×` wall time, S1-M2 CUDA A `82.7 s` vs 1-thread CPU A `55.1 s`) appears absent from the cited OED literature. |
| **H3:** Reproducible frozen benchmark (S1) with same-host baselines | Harman et al. (2020), Bachem et al. (2017) | **PARTIAL** | Benchmark suites exist in ML/coresets and OED papers include standard test problems, though frozen hash-verified Linux x86-64 solver-level suites targeting both CPU and commodity GPU scaling in OED are uncommon. |

## Gap statement (≤ 10 lines)

Classical large-scale optimal design algorithms (Ahipasaoglu–Sun–Todd 2008; Todd 2016; Yu 2010; Harman–Filová–Richtárik 2020) and convex/SOCP formulations (Sagnol 2011; Joshi–Boyd 2009) focus on CPU solvers and asymptotic convergence or exactness.
L16 targets a narrower systems-and-certification gap: solving approximate and finite-scenario standardized maximin D/A designs at `m = 10^6` candidates in pure PyTorch on commodity GPUs (T4) and CPU with float64 optimality certificates (§304, §310/§311).
Crucially, the empirical evidence is *not* uniformly favorable to GPUs: phase-split profiling shows that while CUDA speeds up large candidate scans and multiplicative D/A, maximin A on S1-M2 is dominated by small per-scenario local solves (`82.7 s` CUDA vs `55.1 s` 1-thread CPU in #2204), and float32 `away` D is slower than float64 on T4.
The frozen S1 benchmark (`benchmarks/s1/`) records these positive and negative regimes on a reproducible footing.
