# P15 / L10 Sandwich vs Uniform & Backbone Weight Solve Counts (#2537, A1)

## Question

With exact integer upper bounds $h^{\mathrm{int}}(t)$ on the 77 open F2/F4 $(n, \text{instance})$ pairs from #2535, how many scalarised solves $Q$ does each weight rule (**U** uniform, **S** §340(e) adaptive sandwich, **B** §340(d) dyadic backbone) need to bring $\delta(\Lambda_Q, r_Q)$ within $\tau \in \{10^{-3}, 10^{-4}, 10^{-6}\}$ of the support-function floor $\delta^* = \delta([0, 1], r^*)$, and does **S** need $\le \tfrac{1}{2}$ of **U** at $\tau = 10^{-4}$?

## Inputs and provenance

- **Script:** `reports/p15-l10-sandwich-weights/probe.py` (measured at git SHA `36e00b2fb95e98cd45e5d8052e3e11e3d5e9bf60` on a clean tree, 199 lines ≤ 200)
- **Instances:** 77 open F2/F4 pairs (`seeds`: F2 `7100..7149`, F4 `7200..7249`), importing `enum_nrun`, `nondominated_front`, `pick_nondominated_opt` from `reports/p15-l10-local-exchange/probe.py` and comparing against `reports/p15-l10-certificate-limit/results.json`.
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, torch `2.15.0+cpu`
- **Runtime:** wall `116.2607 s`, summed CPU `223.7812 s`.
- **Near-tie instances (`r_Q ⊈ r*`):** `0` / 77.
- **Scope:** `docs/P15_GATE.md` (§340 appended) and `reports/p15-l10-sandwich-weights/` only; `src/` and `tests/` equal `main`.

## Math used (§271(c), §340(a)–(e), Amendment A1)

- **Support function and floor:** $h^{\mathrm{int}}(t) = \max_{z} [t z_1 + (1-t) z_2]$ over enumerated $n$-run designs; $r^*$ is the set of $V$ extreme upper-hull vertices; $\delta^* = \delta([0, 1], r^*)$ and $\delta([0, 1], r_Q)$ are evaluated exactly via `integer_front_bound` on the breakpoints of $h^{\mathrm{int}}$ plus $\{0, 1\}$.
- **Rules ($Q = 2, \dots, 321$, $\{0, 1\} \subseteq \Lambda_Q$):** **U** uniform `linspace(0, 1, Q)`; **S** §340(e) tangent-intersection insertion in the cell $[a, b]$ maximising $E_{ab}$ (ties → lowest $a$, stops when all $E_{ab} = 0$); **B** §340(d) alternating **S** steps and longest-backbone midpoints.
- **A1 fixed-set decomposition:** $\delta(\Lambda_Q, r_Q) - \delta^* = \underbrace{[\delta(\Lambda_Q, r_Q) - \delta([0, 1], r_Q)]}_{\text{discretisation } \le \omega(\Lambda_Q)} + \underbrace{[\delta([0, 1], r_Q) - \delta^*]}_{\text{point-discovery loss } \ge 0}$.

## Solve counts $Q_{\text{rule}}(\tau)$ and ratios $Q_U / Q_S$ (censored at 321)

| Slice | $N$ | med $V$ | med $\delta^*$ | med $\delta_{\text{hull}}$ | $\tau$ | med $Q_U$ | med $Q_S$ | med $Q_B$ | med $Q_U/Q_S$ | min $Q_U/Q_S$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined | 77 | 3.0 | 0.026882 | 0.026875 | 0.001 | 7.0 | 3.0 | 3.0 | 2.000 | 0.750 |
| Combined | 77 | 3.0 | 0.026882 | 0.026875 | 0.0001 | 19.0 | 4.0 | 5.0 | 5.333 | 1.000 |
| Combined | 77 | 3.0 | 0.026882 | 0.026875 | 1e-06 | 200.0 | 4.0 | 5.0 | 52.000 | 1.000 |
| F2_n4 | 12 | 2.0 | 0.024092 | 0.024078 | 0.001 | 7.5 | 3.0 | 3.0 | 2.333 | 1.000 |
| F2_n4 | 12 | 2.0 | 0.024092 | 0.024078 | 0.0001 | 20.5 | 3.0 | 3.0 | 6.333 | 1.200 |
| F2_n4 | 12 | 2.0 | 0.024092 | 0.024078 | 1e-06 | 238.0 | 3.0 | 3.0 | 76.000 | 4.000 |
| F2_n6 | 23 | 3.0 | 0.028695 | 0.028694 | 0.001 | 8.0 | 4.0 | 4.0 | 2.000 | 0.750 |
| F2_n6 | 23 | 3.0 | 0.028695 | 0.028694 | 0.0001 | 20.0 | 4.0 | 5.0 | 5.667 | 1.000 |
| F2_n6 | 23 | 3.0 | 0.028695 | 0.028694 | 1e-06 | 180.0 | 4.0 | 5.0 | 45.000 | 12.625 |
| F4_n5 | 21 | 2.0 | 0.025370 | 0.025362 | 0.001 | 7.0 | 3.0 | 3.0 | 2.000 | 1.000 |
| F4_n5 | 21 | 2.0 | 0.025370 | 0.025362 | 0.0001 | 17.0 | 3.0 | 3.0 | 5.000 | 1.000 |
| F4_n5 | 21 | 2.0 | 0.025370 | 0.025362 | 1e-06 | 200.0 | 3.0 | 3.0 | 52.600 | 1.000 |
| F4_n7 | 21 | 3.0 | 0.029766 | 0.029764 | 0.001 | 7.0 | 4.0 | 5.0 | 2.000 | 0.857 |
| F4_n7 | 21 | 3.0 | 0.029766 | 0.029764 | 0.0001 | 19.0 | 4.0 | 5.0 | 5.000 | 1.667 |
| F4_n7 | 21 | 3.0 | 0.029766 | 0.029764 | 1e-06 | 210.0 | 4.0 | 5.0 | 50.333 | 10.000 |

## A1 decomposition: discretisation vs point-discovery loss (combined medians, 77 instances)

### At fixed query budgets $Q \in \{11, 21, 41, 81, 161, 321\}$

| $Q$ | U disc | U pdisc | S disc | S pdisc | B disc | B pdisc |
|---:|---:|---:|---:|---:|---:|---:|
| 11 | 9.204270e-04 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| 21 | 4.634852e-04 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| 41 | 3.119907e-04 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| 81 | 1.232660e-04 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| 161 | 7.027921e-05 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| 321 | 3.325075e-05 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |

### At each stopping count $Q_{\text{rule}}(\tau)$

| $\tau$ | U disc | U pdisc | S disc | S pdisc | B disc | B pdisc |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 5.197798e-04 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| 0.0001 | 5.881320e-05 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| 1e-06 | 6.164418e-07 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |

## Oracles

- **O1′ (§340(a) fixed-set bound, A1):** `PASS` (`min(disc) = -2.220e-16`, `max(disc - omega) = 2.220e-16`, `fail = None`).
- **O2 (reproduce #2535 `delta_b` at $Q=11$ and `delta_c[5]` at $Q=321$):** `PASS` (`max_err = 1.110e-16 <= 1e-9` on `Windows-11-10.0.26300-SP0` / torch `2.15.0+cpu`).
- **O3 ($\delta^* \le \delta_c(5) + 10^-12$ and $\delta^* \ge \delta_{\text{hull}} - 10^-6$):** `PASS` (`fail = None`).
- **O4 (exact Fraction, §340(b)/(e)):** `PASS` ($t^2$: uniform $Q=4$ gives $\omega = 1/36$, sandwich $Q=4$ gives $\Lambda = ['0', '1/4', '1/2', '1']$, $\omega = 1/16$; $|t-1/2|$: uniform $Q=4$ gives $\omega = 1/6$, sandwich reaches $\omega = 0$ at $Q=3$).
- **O5 (exact Fraction, A1 three-point counterexample):** `PASS` ($\delta(\Lambda, \{A,C\}) = 1$, $\delta([0,1], \{A,C\}) = 3/5$, $\delta^* = 3/10$, $\omega = 2/5$; old inequality false, O1′ attained with equality).

## Claims

- **PROVED (§340(a)–(d)):** For a fixed point set $r$, $0 \le \delta(\Lambda, r; h) - \delta([0, 1], r) \le \omega(\Lambda)$, and the dyadic backbone guarantees $\omega \le L / [2(B-1)^2]$.
- **CONDITIONAL (float64 evaluation):** Float64 arithmetic without outward rounding is CONDITIONAL; O1′–O5 all passed with zero violations (`max(disc - omega) = 2.22e-16`).
- **OBSERVED:** On the 77 open F2/F4 fronts (median $V = 3.0$ extreme supported vertices), **S** reaches the exact floor in median `4.0` solves at $\tau = 10^{-4}$ (and `4.0` at $\tau = 10^{-6}$) versus `19.0` (`200.0`) for uniform **U** — median ratio $Q_U / Q_S = 5.333\times$ at $\tau = 10^{-4}$ (min `1.000\times`) and `52.000\times$ at $\tau = 10^{-6}$. Backbone **B** needs median `5.0` solves at $\tau = 10^{-4}$.
- **Note on #2535 (A1):** The #2535 11 → 321 change (median `0.0009`) is a joint grid-and-returned-point effect, not a pure grid term; its hull-edge floor (`0.026875` vs $\delta^* = 0.026882$) and CERTIFICATE-LIMITED conclusion stand.

## Decision and next question

- **Decision:** **SANDWICH-GO** (median $Q_U(10^{-4}) / Q_S(10^{-4}) = 5.333 \ge 2.0$, O1′–O5 PASS).
- **Next question:** Expose a library companion to `integer_front_bound` choosing $\Lambda$ by §340(e) from a user scalarisation oracle (once the Architect specifies the API), while the remaining hull-edge certificate gap $\delta^* - \delta_{\text{true}}$ awaits non-scalarised integer-aware $\varepsilon$-constraint bounds ([Math] #2538).
