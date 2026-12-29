# P13 / L08 Research Probe: Outward-Rounded KL Ranking Certificate on P13-C3

## 1. Question & Evidence Cutoff
Can separately certified dual upper witnesses $D_\lambda$ and feasible lower-witness priors give an outward-rounded net-EVSI ranking/abstention certificate on frozen P13-C3, and does this add anything beyond ordinary weak duality + interval arithmetic? Cutoff: `ae5b8c1a`, frozen `benchmarks/p13/cases.py` (2026-12-14, verified on this host), audit `papers/L08/AUDIT.md` (`4c66faab`), frozen float brackets `reports/p13-decision-example/summary.md` L117–L126.

## 2. Method
From §261(a)–(b), $V_d=\min_z h_{\mathrm{KL}}(r(z))=\max_{\pi\in\mathcal{P}} B_d(\pi)$. **Upper witness:** for any rule $z$ and $\lambda>0$, $V_d\le h_{\mathrm{KL}}(r(z))\le D_\lambda(r(z))$ (weak duality; $D_\lambda-q_\lambda\cdot r=\lambda(\rho-\mathrm{KL}(q_\lambda\|p))$). **Lower witness & repair:** any $\pi$ with $\mathrm{KL}(\pi\|p)\le\rho$ gives $V_d\ge B_d(\pi)$; if $\mathrm{KL}(q\|p)>\rho$, $\pi_t=p+t(q-p)$ with $t=\rho/\mathrm{KL}(q\|p)$ satisfies $\mathrm{KL}(\pi_t\|p)\le (1-t)\mathrm{KL}(p\|p)+t\mathrm{KL}(q\|p)=\rho$ by convexity of $\mathrm{KL}(\cdot\|p)$. Candidate $(z,\lambda,\pi)$ come from nominal/`worst_case_risk`/`_kl_rule`, then 90-step golden-section refines $\log\lambda$ on upper endpoint $D_\lambda.\mathrm{hi}$ in `mpmath.iv` (`prec=200`). Ranking certifies $d>d'$ iff $hi_d-lo_{d'}<c_{d'}-c_d$; acquire $d$ iff $lo_{\text{no}}-hi_d-c_d>0$; abstain iff $hi_{\text{no}}-lo_d-c_d<0\;\forall d$.

## 3. Results (`probe.py` commit `2ce565f1`, wall `0.7907 s`, CPU `2.0781 s`)
Host: Windows-11, AMD Ryzen 7 4800H, Python `3.14.6`, torch `2.15.0+cpu`, mpmath `1.3.0`, scipy `1.18.1`. All C3 candidates came from `nominal` / `nominal:wc_prior` (5/6 needed tiny float-boundary repair `repaired=True`); interval widths are $2.8\times 10^{-17}$–$3.6\times 10^{-16}$. Both $\rho\in\{0.02,0.05\}$ certify $d_1>d_0>d_2$ net of cost (confirming the reversal in `summary.md` L126); acquire `{d0,d1}` at $\rho=0.02$ and `{d0,d1,d2}` at $\rho=0.05$ (best $d_1$, abstain=False).

| Case | $\rho$ | $d$ | Certified $[lo_d, hi_d]$ (width $\le 4\text{e-}16$) | Certified gross EVSI | Certified net EVSI | Verdict | Frozen float gross (L117–122) |
|---|---:|---|---|---|---|---|---|
| R0 | 0.05 | $d$ | `[0.17502064930852477, 0.17502064930852478]` | — | — | O1 PASS | — |
| C3 | 0.02 | no | `[0.2397970002, 0.2397970002]` | — | — | baseline | — |
| C3 | 0.02 | $d_0$ | `[0.1799543528, 0.1799543528]` | `[0.059843, 0.059843]` | `[0.009843, 0.009843]` | $d_1>d_0>d_2$; acq | `[0.059843, 0.059843]` |
| C3 | 0.02 | $d_1$ | `[0.1225725385, 0.1225725385]` | `[0.117224, 0.117224]` | `[0.017224, 0.017224]` | **best**; acq | `[0.117224, 0.117224]` |
| C3 | 0.02 | $d_2$ | `[0.0848096913, 0.0848096913]` | `[0.154987, 0.154987]` | `[-0.045013, -0.045013]` | $d_0>d_2$; no acq | `[0.154987, 0.154987]` |
| C3 | 0.05 | no | `[0.3106457293, 0.3106457293]` | — | — | baseline | — |
| C3 | 0.05 | $d_0$ | `[0.2318037811, 0.2318037811]` | `[0.078842, 0.078842]` | `[0.028842, 0.028842]` | $d_1>d_0>d_2$; acq | `[0.078842, 0.078842]` |
| C3 | 0.05 | $d_1$ | `[0.1309038807, 0.1309038807]` | `[0.179742, 0.179742]` | `[0.079742, 0.079742]` | **best**; acq | `[0.179742, 0.179742]` |
| C3 | 0.05 | $d_2$ | `[0.1013575274, 0.1013575274]` | `[0.209288, 0.209288]` | `[0.009288, 0.009288]` | $d_0>d_2$; acq | `[0.209288, 0.209288]` |

## 4. Literature (metadata/abstracts verified; full texts unread; no exhaustive-novelty claim)
- Audit anchors (`papers/L08/AUDIT.md` §3): **Çelen (2012)** (*J. Math. Econ.* 48(6), 404–406); **Li & Zhou (2016)** (*Games Econ. Behav.*, DOI `10.1016/j.geb.2016.01.009`); **Sadler (2015)** (*Theory and Decision* 78(4), 575–586); **Hu & Hong (2012)** (Opt. Online 2012/11/3677); **Ben-Tal et al. (2013)** (*Manage. Sci.* 59(2), 341–357).
- Verified numerics for optimization bounds: **Neumaier & Shcherbina (2004)**, *Math. Program.* 99(2), 283–296, DOI `10.1007/s10107-003-0433-3`; **Jansson (2004)**, *SIAM J. Optim.* 14(3), 914–935, DOI `10.1137/S1052623402416839`.
- **Contribution assessment:** Outward-rounded evaluation of $D_\lambda$ and repaired $B_d(\pi)$ is a direct application of weak duality + interval arithmetic (Neumaier–Shcherbina/Jansson pattern); it provides no design-relevant guarantee beyond standard weak duality.

## 5. Oracles & Failure Injection F1
- **O1 (R0) PASS:** $V_{\text{gate}}\in[lo,hi]$, width `1.50e-17` ($\le 10^{-12}$).
- **O2 (frozen float match) PASS:** all 6 certified gross intervals match live `robust_evsi` midpoints within width $+10^{-9}$ and agree with `summary.md` L117–L122 to all 6 printed decimals.
- **O3 (`scipy.optimize` SLSQP, scipy `1.18.1`) PASS:** independent §261(b) solves agree with all 8 certified C3 intervals (`V_no`, $d_0$–$d_2$ at $\rho=0.02,0.05$) to max distance `4.72e-15` (float64 ULP).
- **F1 (C3 $d_1$, $\rho=0.05$, $\lambda_{\text{root}}=0.229229$, $V_{\text{cert}}\approx 0.130904$):** (i) $\lambda=0.5\lambda_{\text{root}}$ gives $\mathrm{KL}(q_\lambda\|p)=0.222642>0.05$ (**rejected**); repaired $\pi_t$ gives $\mathrm{KL}=0.013425\le 0.05$ (**accepted**, $B=0.119574\le V_{\text{cert}}$). (ii) $\lambda=2\lambda_{\text{root}}$ gives $q_\lambda\cdot r=0.119260<0.130904$ (**fails** as upper witness), while $D_\lambda=0.136816\ge 0.130904$ (**valid** upper witness).

## 6. Status Lines
- **PROVED:** Weak-duality upper bound $V_d\le D_\lambda(r(z))$, feasibility repair $\mathrm{KL}(\pi_t\|p)\le\rho$, and outward-rounded interval enclosures for the exact dyadic inputs of `benchmarks/p13/cases.py`.
- **OBSERVED:** All C3 $\rho\in\{0.02,0.05\}$ net-EVSI rankings ($d_1>d_0>d_2$) and acquisition decisions are rigorously certified with widths $\le 4\times 10^{-16}$; F1 demonstrates both failure modes of uncertified `q_λ·r` / raw `q_λ` witnesses.
- **CONDITIONAL:** Certificates apply to the exact frozen float64 inputs $(p,P_d,U,c)$ and finite-state KL balls; TV ambiguity and mixture optimization over $\xi$ (§261(c)) are not covered.

## 7. Decision: **DEFER**
Correctness-hardening result only: the outward-rounded ranking/abstention certificate is a direct application of weak duality and interval arithmetic (Neumaier–Shcherbina / Jansson pattern) with no new design-theoretic guarantee beyond `papers/L08/AUDIT.md`, so L08 remains **DEFER**red. **Follow-up (optional, falsifiable):** if `worst_case_risk` is ever hardened in `src/`, return $D_\lambda$ (not $q_\lambda\cdot r$) for the upper bound and repair $\mathrm{KL}(q_\lambda\|p)>\rho$ before using $q_\lambda$ as a lower witness.
