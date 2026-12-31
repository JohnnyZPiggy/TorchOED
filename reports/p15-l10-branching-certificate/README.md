# P15 / L10 Integer-Aware Branching Certificate Below the Hull Floor (#2568)

## Question

On the 77 open F2/F4 $(n, \text{instance})$ pairs from #2535 (`58471433`), where every scalarised (support-function) certificate stops at the hull-edge floor $\delta_{\text{hull}}$, do integer-aware branching uppers (§347(e)) inside the threshold decision test (§347(d)) certify coverage below $\delta_{\text{hull}}$, and at what branching depth $s \in \{0, 1, 2\}$?

## Inputs and provenance

- **Script:** `reports/p15-l10-branching-certificate/probe.py` (234 lines $\le 250$; measured at git SHA `1d10af7702e65b4b36b18830b2bdeadbe80ec1b3` on a clean tree).
- **Gate commit:** §347 appended byte-identically to `docs/P15_GATE.md` (block SHA-256 `b97447ee54800a4478d6d399c3af05d5ab8e007bc08de18c056979e0930a7d19`, file SHA-256 `fd70ad72027e986c00ee60617ada16b542fb3ff78cb953552014f8dc8cb3aa79`).
- **Instances:** 77 open F2/F4 pairs (`seeds`: F2 `7100..7149`, $n \in \{4, 6\}$; F4 `7200..7249`, $n \in \{5, 7\}$; $F \in \mathbb{R}^{6 \times 3}$), importing `enum_nrun`, `pick_nondominated_opt`, `covering_gap` from `reports/p15-l10-local-exchange/probe.py` and `extreme_hull_edge_gap`, `LAMS_0` from `reports/p15-l10-certificate-limit/probe.py`. Objectives match #2535 and `compound_design`: $\ell_1(\eta) = \frac{1}{p} \log \det M(\eta)$ and $\ell_2(\eta) = -\log \operatorname{tr} M(\eta)^{-1}$, both maximised. Points at hand $r$ are the 11-weight nondominated optima `rO_5[::32]`.
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`.
- **Runtime:** wall `569.6902 s`, summed CPU `566.375 s`.
- **Scope:** `docs/P15_GATE.md` (§347 block only) and `reports/p15-l10-branching-certificate/`; `src/` and `tests/` equal `main`.

## Math and method

- **Verified gate math (§347, [Math] #2538):** for branch $b$ fixing integer counts $c_B$ on the first $s$ candidates ($\sum c_B \le n$), $\bar{h}_b(\lambda) \ge \max_{\eta \in \text{branch } b} (\lambda \ell_1(\eta) + (1-\lambda)\ell_2(\eta))$ on 41 uniform weights $\Lambda \subset [0, 1]$ gives $U_b(\tau) = \min_{\lambda \in \Lambda, \lambda < 1} (\bar{h}_b(\lambda) - \lambda \tau)/(1-\lambda)$ (or $-\infty$ if $\bar{h}_b(1) < \tau$) and $U^{(s)}(\tau) = \max_b U_b(\tau) \ge U^*(\tau) \ge U_>(\tau)$.
- **Branch FW:** batched Frank-Wolfe on free coordinates (free mass $1 - \sum c_B / n$, uniform start, vertex step to best free gradient coordinate, step $0.5$ at $t=0$ and $2/(t+2)$ for $t \ge 1$, stopping at FW gap $\le 10^-9$ or 3 000 iterations). Ancestor upper minimum is taken per §347(e) to preserve monotonicity. Singular zero-free-mass branches receive $-\infty$. Largest final FW gap across all branches and weights: `3.185e-03`.
- **Certificate:** smallest $\delta \ge 0$ passing the §347(d) test on the nondominated sorted $r$, found by bisection to width $10^{-7}$, reported as $\delta_s = \min(\delta_s^{\text{raw}}, \delta_b)$ where $\delta_b$ is the #2535 11-weight §271(c) value.

## Combined and per-family medians

| Slice | $N$ | med $\delta_b$ | med $\delta_{\text{hull}}$ | med $\delta_{\text{true}}$ | $s$ | med branches | med $\delta_s$ | med $\delta_s/\delta_{\text{hull}}$ | med $\delta_s/\delta_{\text{true}}$ | med FW iters | med wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined | 77 | 0.028073 | 0.026875 | 0.002059 | 0 | 1.0 | 0.028073 | 1.0511 | 10.12 | 123000 | 1.7124 |
| Combined | 77 | 0.028073 | 0.026875 | 0.002059 | 1 | 7.0 | 0.027571 | 1.0485 | 10.12 | 738000 | 2.2052 |
| Combined | 77 | 0.028073 | 0.026875 | 0.002059 | 2 | 28.0 | 0.027263 | 1.0417 | 10.12 | 2583000 | 3.5776 |
| F2_n4 | 12 | 0.025417 | 0.024078 | 0.000000 | 0 | 1.0 | 0.025417 | 1.0513 | inf | 123000 | 1.7130 |
| F2_n4 | 12 | 0.025417 | 0.024078 | 0.000000 | 1 | 5.0 | 0.021052 | 1.0513 | inf | 492000 | 2.0290 |
| F2_n4 | 12 | 0.025417 | 0.024078 | 0.000000 | 2 | 15.0 | 0.020890 | 1.0513 | inf | 1230000 | 2.5825 |
| F2_n6 | 23 | 0.030369 | 0.028694 | 0.003961 | 0 | 1.0 | 0.030369 | 1.0468 | 4.95 | 123000 | 1.7147 |
| F2_n6 | 23 | 0.030369 | 0.028694 | 0.003961 | 1 | 7.0 | 0.030369 | 1.0417 | 4.95 | 738000 | 2.2161 |
| F2_n6 | 23 | 0.030369 | 0.028694 | 0.003961 | 2 | 28.0 | 0.030369 | 1.0320 | 4.95 | 2583000 | 3.5952 |
| F4_n5 | 21 | 0.025474 | 0.025362 | 0.002151 | 0 | 1.0 | 0.025474 | 1.0340 | 4.60 | 123000 | 1.7074 |
| F4_n5 | 21 | 0.025474 | 0.025362 | 0.002151 | 1 | 6.0 | 0.025474 | 1.0340 | 4.60 | 615000 | 2.1138 |
| F4_n5 | 21 | 0.025474 | 0.025362 | 0.002151 | 2 | 21.0 | 0.025474 | 1.0270 | 4.60 | 1845000 | 3.0334 |
| F4_n7 | 21 | 0.030119 | 0.029764 | 0.002016 | 0 | 1.0 | 0.030119 | 1.0663 | 25.59 | 123000 | 1.7079 |
| F4_n7 | 21 | 0.030119 | 0.029764 | 0.002016 | 1 | 8.0 | 0.030119 | 1.0653 | 25.59 | 861000 | 2.2979 |
| F4_n7 | 21 | 0.030119 | 0.029764 | 0.002016 | 2 | 36.0 | 0.027020 | 1.0616 | 25.59 | 3444000 | 4.2409 |

- **Instances strictly below $\delta_{\text{hull}}$ ($\delta_s < \delta_{\text{hull}} - 10^{-9}$):** $s=0$: `0/77`, $s=1$: `6/77`, $s=2$: `11/77`.
- **Instances strictly below $\delta_b$ ($\delta_s^{\text{raw}} < \delta_b - 10^{-9}$):** $s=0$: `0/77`, $s=1$: `6/77`, $s=2$: `11/77`.
- **Combined median raw $\delta_s^{\text{raw}}$ (before $\min(\cdot, \delta_b)$):** $s=0$: `0.069572`, $s=1$: `0.060290`, $s=2$: `0.051615` (vs median $\delta_b = 0.028073$).

## Oracles

- **O1 (containment, $\delta_s \ge \delta_{\text{true}} - 10^{-9}$ on all $77 \times 3$):** `PASS` (`min_slack = 0.00e+00`).
- **O2 (exactness of full branching $s=6$ on first 10 instances, $|\delta_6 - \delta_{\text{true}}| \le 2 \times 10^{-7}$):** `PASS` (`max_err = 8.70e-08`).
- **O3 (monotonicity, $\delta_2 \le \delta_1 + 10^{-9} \le \delta_0 + 2 \times 10^{-9}$ on all 77):** `PASS` (`max_viol = 0.00e+00`).

## Status labels

- **PROVED:** §347(a)-(g) monotonicity, threshold decision validity, and exact full-branching equivalence (in `docs/P15_GATE.md`, verified [Math] #2538).
- **OBSERVED:** On the 77 open F2/F4 instances, branching depths $s \in \{0, 1, 2\}$ yield Combined median $\delta_s / \delta_{\text{hull}}$ of `1.0511`, `1.0485`, `1.0417` (with `11/77` instances below $\delta_{\text{hull}}$ at $s=2$), while exact $s=6$ enumeration (O2) recovers $\delta_{\text{true}}$ to `8.70e-08`.
- **CONDITIONAL:** All numerical FW upper bounds, $\log \det$, and $-\log \operatorname{tr} M^{-1}$ evaluations are in IEEE float64 without outward rounding.

## Decision and next question

- **Decision:** **BRANCH-NO-GO** — Combined median $\delta_s / \delta_{\text{hull}}$ is `1.0511` ($s=0$), `1.0485` ($s=1$), and `1.0417` ($s=2$), none $\le 0.5$ (and $s=0$ does not lie below $\delta_{\text{hull}}$), with O1-O3 PASS.
- **Interpretation:** Fixing the first 1 or 2 of 6 candidates leaves 4-5 continuous free coordinates whose continuous relaxation upper bound $\bar{h}_b(\lambda)$ still sits well above the discrete integer image (median raw $\delta_2^{\text{raw}} = 0.051615$ vs $\delta_b = 0.028073$ and $\delta_{\text{hull}} = 0.026875$), so $\min(\delta_s^{\text{raw}}, \delta_b)$ rarely improves over $\delta_b$ at $s \le 2$.
- **Next question:** Identify whether the continuous relaxation term (FW branch uppers $\bar{h}_b$ vs exact integer branch optima) or the threshold test is binding at $s \in \{1, 2, 3\}$.
