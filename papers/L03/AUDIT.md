# L03 Literature and Novelty Audit

## Search log

| Date | Query / scope | Databases / venues | Notes |
|---|---|---|---|
| 2026-12-23 | Mixed-precision linear algebra, iterative refinement (`Carson Higham 2018`, `Higham Mary 2022`, `Abdelfattah et al. 2021`, `Higham 2002`) | SIAM, Cambridge Acta Numerica, SAGE | Verified DOIs |
| 2026-12-23 | Verified / interval arithmetic (`Rump 2006`, `Rump 2010`, `Moore Kearfott Cloud 2009`) | Springer BIT, Cambridge Acta Numerica, SIAM | Verified DOIs |
| 2026-12-23 | GPU mixed precision (`Haidar et al. 2018`, `Micikevicius et al. 2018`) | IEEE SC18, ICLR/arXiv | Verified DOI / arXiv ID |
| 2026-12-23 | Safe screening in convex optimization & optimal design (`El Ghaoui et al. 2010`, `Ndiaye et al. 2017`, `Pronzato 2003`, `Harman Pronzato 2007`, `Pronzato 2013`) | arXiv, JMLR, Elsevier SPL | Verified DOIs / arXiv IDs |

## Verified closest works (14)

1. **Carson & Higham (2018)** — *SIAM J. Sci. Comput.*, `10.1137/17M1140819`. Three-precision iterative refinement analysis for linear systems with separate factorization, working, and residual precisions. Does not address candidate screening or optimal experimental design certificates.
2. **Higham & Mary (2022)** — *Acta Numerica* 31:347–414, `10.1017/S0962492922000022`. Surveys mixed-precision algorithms across numerical linear algebra (LU/QR/Cholesky, iterative refinement, preconditioning). General NLA survey; no OED optimality-certificate screening.
3. **Abdelfattah et al. (2021)** — *Int. J. High Perform. Comput. Appl.*, `10.1177/10943420211003313`. Surveys mixed-precision methods in numerical linear algebra for HPC/GPU architectures. Does not cover safe elimination of design candidates.
4. **Higham (2002)** — *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM, `10.1137/1.9780898718027`. Standard rounding-error bounds (`γ_n`, triangular solves, Cholesky) that underpin P11 §246 and P3 §310/§311/§315.
5. **Rump (2010)** — *Acta Numerica* 19:287–449, `10.1017/S096249291000005X`. Surveys rigorous verification methods using floating-point arithmetic, including interval enclosures and rounding-aware bounds.
6. **Rump (2006)** — *BIT Numer. Math.* 46:433–452, `10.1007/s10543-006-0056-1`. Rigorous verification of positive definiteness of symmetric matrices via floating-point Cholesky with rounding-error bounds. Directly analogous to certifying the information-matrix kernel.
7. **Moore, Kearfott & Cloud (2009)** — *Introduction to Interval Analysis*, SIAM, `10.1137/1.9780898717716`. Foundations of interval arithmetic and outward rounding used conceptually in interval screening.
8. **Haidar, Tomov, Dongarra & Higham (2018)** — *SC '18*, pp. 603–613, `10.1109/SC.2018.00050`. Uses GPU Tensor Cores (FP16) inside mixed-precision iterative refinement solvers to accelerate dense linear solves while preserving accuracy.
9. **Micikevicius et al. (2018)** — *ICLR 2018*, `arXiv:1710.03740`. Mixed-precision training with FP32 master weights and loss scaling. Heuristic accuracy preservation without formal optimality certificates.
10. **El Ghaoui, Viallon & Rabbani (2010)** — `arXiv:1009.4219`. Introduces safe feature elimination for Lasso and sparse supervised learning via dual-feasibility bounds; exact arithmetic assumed.
11. **Ndiaye, Fercoq, Gramfort & Salmon (2017)** — *JMLR* 18(128):1–33, `arXiv:1611.05780`. Gap safe screening rules using duality-gap spheres whose radii shrink to zero during optimization; does not incorporate float32-vs-float64 rounding envelopes.
12. **Pronzato (2003)** — *Statist. Probab. Lett.* 63(3):223–228, `10.1016/S0167-7152(03)00081-6`. Eliminates provably non-optimal support points in D-optimum design algorithms using exact variance-function bounds.
13. **Harman & Pronzato (2007)** — *Statist. Probab. Lett.* 77(1):90–94, `10.1016/j.spl.2006.05.014`. Tightens D-optimal support-point elimination bounds over Pronzato (2003).
14. **Pronzato (2013)** — *Statist. Probab. Lett.* 83(12):2721–2728, `10.1016/j.spl.2013.09.009`. Extends safe support delimitation to Kiefer's `Φ_p`-class criteria (including A- and D-optimality); exact arithmetic assumed.

### NOT_VERIFIED
None.

## Claim-by-claim verdict table

| Claim | Closest prior work | Verdict | Rationale |
|---|---|---|---|
| **H1:** Float32 scan + float64 certificate preserves decision (no false skip) at stated cost | Higham (2002), Rump (2006, 2010), Carson & Higham (2018) | **PARTIAL** | The underlying rounding-error and positive-definiteness verification tools are classical; combining them into a skip-margin certificate for D/A approximate and maximin OED scans with measured certification overhead (PR #2199 handoff, `docs/CAPABILITY_MATRIX.md` P3 row: §307 certified margin vs earlier ad-hoc `1e-9` margin costs `7.6 s` vs `5.3 s` on S1-A2 and `67.6 s` vs `50.3 s` on S1-A3 — a slowdown from certification, not a float32 effect) is application-specific integration. |
| **H2:** Interval screening gives certified candidate elimination in low precision | Pronzato (2003, 2013), Harman & Pronzato (2007), Ndiaye et al. (2017) | **PLAUSIBLY NEW** | Safe screening for OED and sparse optimization is established in exact arithmetic, while interval arithmetic is established in NLA; deriving a-priori float32 sensitivity intervals (§253/§276) with zero per-candidate float64 work and integrating them into `maximin_design(scan="float32")` appears distinct from cited works. |
| **H3:** Measured CPU/CUDA speed and accuracy trade-offs (with negative results) | Haidar et al. (2018), Abdelfattah et al. (2021), Micikevicius et al. (2018) | **PARTIAL** | GPU mixed-precision trade-offs are widely documented in dense NLA and deep learning; the empirical OED-specific finding that float32 `away` D has f32/f64 wall ratio `1.290–1.991×` (slower) at `m = 10⁵–10⁶` on T4 (#1993) and `scan="float32"` gives modest gains (`1.23×` CUDA D, `1.01×` CUDA A on S1-M2) is associated with rank-1 update / local-solve dominance rather than scan bandwidth. |

## Gap statement (≤ 10 lines)

Classical safe screening in optimal design (Pronzato 2003, 2013; Harman & Pronzato 2007) and sparse optimization (El Ghaoui et al. 2010; Ndiaye et al. 2017) assumes exact arithmetic, while mixed-precision linear algebra (Carson & Higham 2018; Higham & Mary 2022) and rigorous verification (Rump 2006, 2010) do not target candidate-set screening in OED.
The narrow gap explored in L03 is coupling a-priori float32 sensitivity bounds (§253/§276) and float64 kernel/step-factor skip margins (§307/§310/§311) directly into active-set and Frank–Wolfe OED solvers, paired with an honest empirical accounting on CPU and T4 CUDA.
In the repository's measurements, float32 is *not* a universal speedup: `maximin_design(scan="float32")` gives `1.15–1.23×` on S1-M2 D and `1.01×` on A, while `gram="float32"` on `away` D has f32/f64 wall ratio `1.290–1.991×` (slower) at `m = 10⁵–10⁶` on T4 (#1993) and `0.97–0.99×` speedup on CPU.
This narrows the defensible contribution to certification correctness and diagnostic characterization of when low-precision screening pays off.
