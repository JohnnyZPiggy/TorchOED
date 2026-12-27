# L12 Literature Audit and Distinctness Decision

**Date:** 2026-12-27 UTC · **Cutoff:** `main` at `ce4c1e64`
**Scope:** Certified finite-shot Bayesian quantum measurement design (§274), POVM Fisher / SLD bounds and allocation certificates (§269), and robust noisy/two-stage allocation (§270).

## 1. Search Log (all verified 2026-12-27 UTC via `search_web` or reused from `papers/L01/references.bib`)

| Query | Resolved URL / Identifier | Date (UTC) |
|---|---|---|
| `"Helstrom" "Quantum Detection and Estimation Theory" 1976 Academic Press DOI OR ISBN` | ISBN `978-0-12-340050-5` (Academic Press, 1976) | 2026-12-27 |
| `"Braunstein" "Caves" "Statistical distance and the geometry of quantum states" PRL 1994 DOI` | `https://doi.org/10.1103/PhysRevLett.72.3439` | 2026-12-27 |
| `"Paris" "Quantum estimation for quantum technology" 2009 International Journal of Quantum Information DOI arXiv` | `https://doi.org/10.1142/S0219749909004839` / `arXiv:0804.2981` | 2026-12-27 |
| `"Liu" "Yuan" "Lu" "Wang" "Quantum Fisher information matrix and multiparameter estimation" J. Phys. A 2020 DOI arXiv` | `https://doi.org/10.1088/1751-8121/ab5d4d` / `arXiv:1907.08037` | 2026-12-27 |
| `"Gill" "Massar" "State estimation for large ensembles" Physical Review A 2000 DOI` | `https://doi.org/10.1103/PhysRevA.61.042312` | 2026-12-27 |
| `"Blume-Kohout" "Optimal, reliable estimation of quantum states" New Journal of Physics 2010 DOI arXiv` | `https://doi.org/10.1088/1367-2630/12/4/043034` / `quant-ph/0611080` | 2026-12-27 |
| `"Huszár" "Houlsby" "Adaptive Bayesian quantum tomography" Physical Review A 2012 DOI arXiv` | `https://doi.org/10.1103/PhysRevA.85.052120` / `arXiv:1107.0895` | 2026-12-27 |
| `"Granade" "Ferrie" "Wiebe" "Cory" "Robust online Hamiltonian learning" New Journal of Physics 2012 DOI arXiv` | `https://doi.org/10.1088/1367-2630/14/10/103013` / `arXiv:1207.1655` | 2026-12-27 |
| `"Mahler" "Rozema" "Darabi" "Ferrie" "Blume-Kohout" "Steinberg" "Adaptive Quantum State Tomography Improves Accuracy Quadratically" PRL 2013 DOI arXiv` | `https://doi.org/10.1103/PhysRevLett.111.183601` / `arXiv:1303.0436` | 2026-12-27 |
| `"Granade" "Combes" "Cory" "Practical Bayesian tomography" New Journal of Physics 2016 DOI arXiv` | `https://doi.org/10.1088/1367-2630/18/3/033024` / `arXiv:1509.03770` | 2026-12-27 |
| `"Struchalin" "Pogorelov" "Straupe" "Kravtsov" "Radchenko" "Kulik" "Experimental adaptive quantum tomography of two-qubit states" PRA 2016 DOI arXiv` | `https://doi.org/10.1103/PhysRevA.93.012103` / `arXiv:1510.05303` | 2026-12-27 |
| `"Gill" "Levit" "Applications of the van Trees inequality: a Bayesian Cramér-Rao bound" Bernoulli 1995 DOI` | `https://doi.org/10.2307/3318681` | 2026-12-27 |
| Reused verified record from `papers/L01/references.bib` (Kiefer & Wolfowitz 1960) | `https://doi.org/10.4153/CJM-1960-030-4` | 2026-12-27 |
| Reused verified record from `papers/L01/references.bib` (Pukelsheim 2006) | `https://doi.org/10.1137/1.9780898719109` | 2026-12-27 |

## 2. Closest Prior Works (14 verified)

1. **Helstrom (1976)**, *Quantum Detection and Estimation Theory*, ISBN `978-0-12-340050-5` — Establishes the SLD quantum Cramér–Rao bound (**classical**). **Relation:** Foundation for C1's $F_s \preceq J$; never claimed as new.
2. **Braunstein & Caves (1994)**, *Statistical distance and the geometry of quantum states*, PRL 72(22), 3439–3443, DOI `10.1103/PhysRevLett.72.3439` — Proves $F_s \preceq J$ and single-parameter attainability (**classical**). **Relation:** Direct classical basis for C1 (§269(c)).
3. **Paris (2009)**, *Quantum estimation for quantum technology*, IJQI 7(S1), 125–137, DOI `10.1142/S0219749909004839` — Standard review of SLD/QFI and eigenbasis formula (**classical**). **Relation:** Classical reference for C1's SLD formula.
4. **Liu et al. (2020)**, *Quantum Fisher information matrix and multiparameter estimation*, J. Phys. A 53(2), 023001, DOI `10.1088/1751-8121/ab5d4d` — Reviews multiparameter QFI, incompatibility, and noisy channels. **Relation:** Background for C1–C2; does not construct finite-shot Bayes-risk intervals or simplex allocation certificates (C3).
5. **Gill & Massar (2000)**, *State estimation for large ensembles*, PRA 61, 042312, DOI `10.1103/PhysRevA.61.042312` — Derives separable-measurement Fisher trade-off bounds and two-stage asymptotically optimal qubit tomography. **Relation:** Classical precursor to C1 (strict gap $J - F(\xi) \succ 0$) and C2 (two-stage asymptotic optimality).
6. **Blume-Kohout (2010)**, *Optimal, reliable estimation of quantum states*, NJP 12, 043034, DOI `10.1088/1367-2630/12/4/043034` — Advocates Bayesian mean estimation for finite-shot quantum tomography. **Relation:** Estimator context for C3 ($R(n)$ is Bayes risk of the posterior mean); does not derive allocation-optimality certificates $U(n) - \ell$.
7. **Huszár & Houlsby (2012)**, *Adaptive Bayesian quantum tomography*, PRA 85, 052120, DOI `10.1103/PhysRevA.85.052120` — Sequential Bayesian experimental design choosing measurements to maximize expected information gain. **Relation:** Heuristic adaptive Bayesian tomography; provides no finite-shot Bayes-risk lower bound or certified optimality gap (C3).
8. **Granade et al. (2012)**, *Robust Online Hamiltonian Learning*, NJP 14, 103013, DOI `10.1088/1367-2630/14/10/103013` — Sequential Monte Carlo Bayesian experimental design for quantum systems. **Relation:** Numerical Bayesian design without deterministic finite-shot Bayes-risk enclosures (C3).
9. **Mahler et al. (2013)**, *Adaptive Quantum State Tomography Improves Accuracy Quadratically*, PRL 111(18), 183601, DOI `10.1103/PhysRevLett.111.183601` — Demonstrates two-stage adaptive qubit tomography experimentally and theoretically. **Relation:** Direct precursor to C2 (§270(d)); L12 adds finite-$N$ pilot-failure diagnostics and noisy robust allocation.
10. **Granade, Combes & Cory (2016)**, *Practical Bayesian Tomography*, NJP 18, 033024, DOI `10.1088/1367-2630/18/3/033024` — Practical finite-shot Bayesian tomography with noise models and credible regions. **Relation:** Practical Bayesian tomography framework; does not prove convex two-sided Bayes-risk intervals $L \le R \le U$ over shot allocations (C3).
11. **Struchalin et al. (2016)**, *Experimental Adaptive Quantum Tomography of Two-Qubit States*, PRA 93, 012103, DOI `10.1103/PhysRevA.93.012103` — Adaptive two-qubit tomography reducing MSE over fixed protocols. **Relation:** Empirical context for C1–C2; no finite-shot risk certificate (C3).
12. **Gill & Levit (1995)**, *Applications of the van Trees inequality: a Bayesian Cramér-Rao bound*, Bernoulli 1(1/2), 59–79, DOI `10.2307/3318681` — Multivariate van Trees inequality (**classical**). **Relation:** Classical ingredient for C3's lower bound $L(n)$; L12 pairs it with linear-Bayes $U(n)$ and convex simplex duality over noisy POVMs.
13. **Kiefer & Wolfowitz (1960)**, *The Equivalence of Two Extremum Problems*, Can. J. Math. 12, 363–366, DOI `10.4153/CJM-1960-030-4` — Equivalence theorem for D-optimal designs (**classical**). **Relation:** Classical basis for C1's D-optimality certificate; never claimed as new.
14. **Pukelsheim (2006)**, *Optimal Design of Experiments*, SIAM, DOI `10.1137/1.9780898719109` — Convex duality and D/A/E efficiency certificates (**classical**). **Relation:** Classical basis for C1–C2 allocation duality certificates; never claimed as new.

## 3. Distinctness Decision Table (E3)

| Claim | Gate § | Classification | Rationale |
|---|---|---|---|
| **C1** (POVM Fisher, singular boundary, SLD bound, D/A/E allocation certificates) | §269 | `classical up to specialisation` | SLD/Helstrom bound (Helstrom 1976; Braunstein & Caves 1994) and Kiefer–Wolfowitz/Pukelsheim duality certificates are **classical**; §269 specialises them to finite POVM pools with explicit singular-boundary handling. Never claimed as new. |
| **C2** (Averaged/worst-case robust allocation, noise/readout, two-stage rule) | §270 | `classical up to specialisation` | Convex averaged/minimax optimal-design duality, QFI/readout data-processing monotonicity, and two-stage adaptive tomography (Gill & Massar 2000; Mahler et al. 2013) are classical/established; §270 adds explicit fixed-setting channel non-monotonicity and finite-$N$ pilot-failure diagnostics. |
| **C3** (Finite-shot Bayes-risk interval $L(n) \le R(n) \le U(n)$ and certified allocation optimality gap $R(n) - \min R \le U(n) - \ell$) | §274 | `not covered` | Although van Trees (Gill & Levit 1995) and linear-Bayes bounds are classical ingredients, combining them into a computable convex two-sided finite-shot Bayes-risk enclosure with a supporting-hyperplane allocation optimality certificate over noisy two-outcome single-qubit POVMs under $\pi_\alpha$ priors is not covered in the audited works (scope caveat: single qubit, $\pi_\alpha$ only, median $U/L = 1.50$, max $4.02$ at small $N$). |

### Decision Line
**Decision: `NARROW`** — SLD/Helstrom bounds, Fisher-information duality/equivalence certificates, and two-stage adaptive tomography (C1–C2, §269–§270) are `classical up to specialisation` and not claimed as new; L12 narrows its distinct central claim to the computable finite-shot two-sided Bayes-risk interval $L(n) \le R(n) \le U(n)$ and supporting-hyperplane allocation optimality certificate $R(n) - \min R \le U(n) - \ell$ for noisy two-outcome single-qubit POVMs under $\pi_\alpha$ priors (C3, §274), with C1–C2 retained as supporting framework and boundary diagnostics.
