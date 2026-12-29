# P8 / L04 Research Probe: Safe Adaptive CG Allocation for §198(d) Gap Certificates

## 1. Evidence Map (cutoff `ae5b8c1a`)
- **Source:** `src/torchoed/solvers/sensor.py` (`sensor_placement` L48, `sensor_logdet_bounds` L189, `sensor_gap_bound` L244, `sensor_round` L315, `sensor_a_placement` L415); `src/torchoed/certificates/sensor.py` (`sensor_a_certificate` L42).
- **Gates (`docs/P8_GATE.md`, blob `5c4ddf8b4aebfcd641910bc8c8fc49f537269576`):** §198(a)–(e) L5–L12, §205(a)–(d) L22–L28, §209 L37–L43, §214 L55–L61. **Not L04 evidence:** §244 (L103), §245 (L113), §247 (L122) concern OE input spectra (L09).
- **Tests:** `tests/test_sensor_placement.py`, `test_sensor_bounds.py`, `test_sensor_probe_count.py`, `test_sensor_round.py`, `test_sensor_a_placement.py`, `test_sensor_a_certificate.py`, `test_sensor_a_probe_count.py`, `test_p8_poisson_example.py`, `test_public_api.py`, `test_api_return_keys.py`, `test_selection.py`.
- **Reports:** `reports/p8-sensor-1e6/`, `reports/p8-sensor-gpu/`.

## 2. Method
For $B(w)=I_n+\sigma^{-2}UD_wU^\top$ ($\lambda_{\min}(B)\ge 1$) and approximate solves $x_i$ with residual $r_i=u_i-Bx_i$, §198(d) gives $\partial_i\Psi\in[l_i,h_i]=\sigma^{-2}[u_i^\top x_i-\|u_i\|\|r_i\|,u_i^\top x_i+\|u_i\|\|r_i\|]\cap\sigma^{-2}[q_i,q_i+\|r_i\|^2]\cap[0,\sigma^{-2}\|u_i\|^2]$ ($q_i=2u_i^\top x_i-x_i^\top Bx_i$) and $\bar G=\sum_{i\in\text{top-}k(h)}h_i-\sum_i w_i l_i\ge \Psi^*-\Psi(w)$. These are **float64 bounds, not interval certificates**. Uniform **U** mirrors `sensor_gap_bound` for $t\in\{10^{-1},\dots,10^{-10}\}$ (recording both library residual $\bar G_{\text{res}}$ and intersected $\bar G_{\text{int}}$). Adaptive **A** starts all $m$ columns with 1 CG step, then each round steps the $\lceil m/10\rceil$ eligible columns with largest $\mathbf{1}_{i\in\text{top-}k(h)}(h_i-l_i)+w_i(h_i-l_i)$, excluding safe columns ($w_i=0$, outside top-$k$, $h_i<l_{(k)}$).

## 3. Literature (publisher metadata/abstracts verified; full texts unread)
- **Harman & Pronzato (2007)**, *Statist. Probab. Lett.* 77(1), 90–94, DOI `10.1016/j.spl.2006.05.014`: safe deletion of non-optimal support points in D-optimal design.
- **Pronzato (2013)**, *Statist. Probab. Lett.* 83(12), 2721–2728, DOI `10.1016/j.spl.2013.09.009`: support delimitation for Kiefer's $\Phi_p$-class.
- **Jaggi (2013)**, *Proc. 30th ICML*, PMLR 28(1), 427–435: inexact-LMO Frank–Wolfe convergence and duality gap.
- **Alexanderian, Petra, Stadler & Ghattas (2014)**, *SIAM J. Sci. Comput.* 36(5), A2122–A2148, DOI `10.1137/130933381`, and **(2016)**, *SIAM J. Sci. Comput.* 38(1), DOI `10.1137/140992564`: matrix-free A-optimal OED for linear/nonlinear Bayesian inverse problems.
- **Comparison:** Safe top-$k$ elimination echoes Harman–Pronzato/Pronzato support screening applied to inexact §198(d) gradient intervals; no cited work combines per-column CG allocation with the §198(d) quadratic bound, but the adaptive rule itself is a straightforward priority heuristic.

## 4. Results (`probe.py` commit `c7755197`, wall `38.3301 s`, CPU `305.8906 s`)
Host: Windows-11, AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1`), Python `3.14.6`, torch `2.15.0+cpu`. Quadratic bounds bind on 12/12 columns (S2) and 300/300 (S3) at termination. Because $\bar G\ge G(w)$ and $G(w)>10^{-4}$ on all three cases, $\bar G\le 10^{-4},10^{-6}$ are mathematically unattainable; excess $\bar G-G(w)\le\tau$ is shown in parentheses.

| Case | $\tau$ | Uniform best $t$ / matvecs (res \| int) | Adaptive matvecs | Ratio (A/U int) | Final $\bar G$ | Exact $G(w)$ | Int. loss (§205) |
|---|---:|---|---:|---:|---:|---:|---:|
| S1 | $10^{-2},10^{-4},10^{-6}$ | none \| none (exc: $10^{-1}$ / 7) | none (exc: 7) | — (1.000) | `2.222222e-01` | `2.222222e-01` | `0.185855` |
| S2 | $10^{-2}$ | $10^{-4}$ / 94 \| $10^{-2}$ / 68 | 54 | `0.794` | `9.262757e-04` | `9.262757e-04` | `3.974225` |
| S2 | $10^{-4}$ / $10^{-6}$ | none \| none (exc: $10^{-3}$/87; $10^{-4}$/94) | none (exc: 64; 76) | — (`0.736`; `0.809`) | `9.262757e-04` | `9.262757e-04` | `3.974225` |
| S3 | $10^{-2}$ | none (>300k) \| $10^{-5}$ / 167,705 | 155,460 | `0.927` | `9.894263e-04` | `9.894262e-04` | `808.022967` |
| S3 | $10^{-4}$ / $10^{-6}$ | none \| none (exc: $10^{-6}$/205,042; $10^{-7}$/241,374) | none (exc: 181,500; 192,840) | — (`0.885`; `0.799`) | `9.894263e-04` | `9.894262e-04` | `808.022967` |

## 5. Oracles (all PASS)
- **O1 (validity) PASS:** 0 violations across all uniform $t$ and adaptive rounds + final exact-residual check on S1–S3.
- **O2 (integer) PASS:** 0 violations on S1 ($\Psi_{\text{int}}^*=\log 7=1.945910$) and S2 ($\Psi_{\text{int}}^*=9.553786$).
- **O3 (instrumentation) PASS:** max relative error vs `sensor_gap_bound` is `0.0` (S1), `0.0` (S2), `3.22e-16` (S3) ($\le 10^{-12}$).
- **O4 (exact gradients) PASS:** S1 max error vs $(5/9,5/9,5/9,1)$ is `0.0` ($\le 10^{-10}$).

## 6. Status Lines
- **PROVED:** §198(d) residual/quadratic gradient intervals and $\bar G\ge\Psi^*-\Psi(w)$ hold for any approximate solves $x_i$; §205(a) integer loss bound.
- **OBSERVED:** On S3, `sensor_placement(..., tol=1e-3)` leaves $300/300$ positive weights (`safe_peak=0`) and $G(w)=9.894\times 10^{-4}$; the §198(d) quadratic bound drives the main gain over library `sensor_gap_bound` (which never reaches $10^{-2}$ in 300k matvecs), while adaptive allocation saves only 7–20% over uniform intersected CG (`0.927x` at $\tau=10^{-2}$; `0.799x` at excess $10^{-6}$).
- **CONDITIONAL:** Float64 arithmetic without outward rounding; S2/S3 `randn` inputs are host-specific (Windows torch `2.15.0+cpu`).

## 7. Decision: **DEFER**
Fails the predeclared GO bar on S3 ($\bar G\le 10^{-4},10^{-6}$ are unattainable at $G(w)=9.894\times 10^{-4}$, and at $\tau=10^{-2}$ adaptive/uniform-intersected is `0.927x > 0.5x`); the observed speedup over library `sensor_gap_bound` comes from the already-committed §198(d) quadratic bound rather than adaptive allocation, which does not constitute a standalone paper contribution beyond Harman–Pronzato/Pronzato screening and Jaggi's inexact-FW framework. **Follow-up (optional, falsifiable):** test adaptive CG on sparse iterates ($|\text{supp}(w)|\ll m$, e.g. away-step FW or post-pruned $w$ at $G(w)\le 10^{-7}$) where safe screening can actually eliminate $>80\%$ of columns.
