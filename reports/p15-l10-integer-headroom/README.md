# P15 / L10 Research Probe: Integer-Aware Upper-Bound Headroom on §271(c) Front Tolerance

## 1. Question & Inputs
After fixing `round_compound_design` for duplicate candidate rows and $n < S$ (§271(a)), on instances where the rounded designs do not already cover the $n$-run front ($\delta_{\text{true}} > 10^{-9}$, "open" instances), how much of the §271(c) front tolerance $\delta$ would even the ideal integer upper bound $u_\lambda^{\text{int}} = \max_{\eta\text{ }n\text{-run}} \Phi_\lambda(\eta)$ remove?
- **F2**: 50 instances ($m=6, p=3$, seeds `7100..7149`), $n \in \{4, 6\}$ (same generator and 11-point $\Lambda$ as `reports/p15-l10-unsupported-front/probe.py`).
- **F4**: 50 instances ($m=6, p=3$, seeds `7200..7249`), $n \in \{5, 7\}$.
- **F3**: duplicate-row quadratic case ($x=(-1,0,1,1)$, $n=3$).

## 2. Results (`probe.py` commit `d8ace4b0`, wall `148.9189 s`, CPU `1189.5312 s`)
Host: `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`.

### Headroom Summary ($h = \delta_{\text{int}} / \delta$ on open instances with $\delta_{\text{true}} > 10^{-9}$)
| Slice | Total | All 11 rounded | Open | Median $h$ | Frac $h \le 0.5$ | Median $\delta_{\text{int}}-\delta_{\text{true}}$ | Median $\delta$ | Median $\delta_{\text{int}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F2 ($n=4$) | `50` | `50` | `12` | `0.4298` | `66.67%` | `0.000000` | `0.066964` | `0.000000` |
| F2 ($n=6$) | `50` | `50` | `23` | `0.6053` | `30.43%` | `0.004165` | `0.055151` | `0.024909` |
| F4 ($n=5$) | `50` | `50` | `21` | `0.3910` | `71.43%` | `0.000000` | `0.070419` | `0.011580` |
| F4 ($n=7$) | `50` | `50` | `21` | `0.5781` | `28.57%` | `0.011308` | `0.030664` | `0.006309` |
| **Combined F2 $\cup$ F4** | `200` | `200` | `77` | `0.5355` | `46.75%` | `0.000000` | `0.057208` | `0.007530` |

### Previously Failing Cases (after Part-1 §271(a) Fix)
| Case | All 11 $\lambda$ rounded | $\delta$ | $\delta_{\text{int}}$ | $\delta_{\text{true}}$ |
|---|---:|---:|---:|---:|
| F3 ($n=3$, duplicate row) | `yes` | `0.117783` | `0.000000` | `0.000000` |
| F2 ($n=4$, idx `0`, earlier $S>n$) | `yes` | `0.099806` | `0.037508` | `0.037508` |
| F2 ($n=4$, idx `39`, earlier $S>n$) | `yes` | `0.113075` | `0.097016` | `0.097016` |

## 3. Oracles
- **O1 (PASS):** $\min(\delta - \delta_{\text{int}}) = `0.002282` \ge -10^{-12}$ and $\min(\delta_{\text{int}} - \delta_{\text{true}}) = `0.00e+00` \ge -10^{-12}$ across all 201 instances.
- **O2 (PASS):** $\max(u_\lambda^{\text{int}} - u_\lambda) = `-7.29e-12` \le 10^{-12}$.
- **O3 (PASS):** §271(e) oracle max error `2.22e-16` ($\le 10^{-12}$).
- **O4 (PASS):** F2 earlier-rounded medians match `reports/p15-l10-unsupported-front/results.json` to `0.0e+00` ($n=4$, 48 instances) and `0.0e+00` ($n=6$, 50 instances), and new vs old where all 11 $\lambda$ have $S \le n$ has max error `0.0e+00` (same Windows torch 2.15.0+cpu host).

## 4. Status Lines
- **PROVED:** Merging identical candidate rows preserves $M(\xi)$ and all §271 objectives; the §271(a) maximal-$\rho$ rule applies for $n < S$; $u_\lambda^{\text{int}}$ is a valid upper bound in §271(c), giving $\delta \ge \delta_{\text{int}} \ge \delta_{\text{true}}$.
- **OBSERVED:** All `200/200` F2 $\cup$ F4 instances and F3 now round on all 11 $\lambda$. Across the `77` open instances, median headroom is `h = 0.5355` (`46.75%` have $h \le 0.5$): ideal integer bounds cut $\delta$ by $>2\times$ at $n \in \{4, 5\}$ (`0.4298`/`0.3910`) but less at $n \in \{6, 7\}$ (`0.6053`/`0.5781`), where the finite-$\Lambda$ residual rises to `0.0042`/`0.0113`.
- **CONDITIONAL:** Random `randn` instances are host-specific (Windows torch `2.15.0+cpu`); float64 bounds, not outward-rounded.

## 5. Decision: **NO-GO**
Falsification rule requires $\ge 10$ open instances and median $h \le 0.5$; observed `77` open instances with median $h = 0.5355 > 0.5$. Because the combined headroom does not clear $2\times$ (especially at $n \in \{6, 7\}$ where finite-$\Lambda$ coarseness and the rounded points at hand dominate), do not dispatch a `[Math]` Issue for an integer-aware upper bound. **Next question:** adaptive $\lambda$ refinement using §271(c) `next_lambda` to shrink both the finite-$\Lambda$ residual and the rounded-front coverage gap.
