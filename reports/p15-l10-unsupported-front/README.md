# P15 / L10 Research Probe: §271(c) Integer-Front Tolerance vs True Coverage

## 1. Question & Evidence Cutoff
How loose is the §271(c) integer-front tolerance $\delta$ relative to the true coverage tolerance $\delta_{\text{true}}$ of the exact $n$-run D–A front (including unsupported Pareto designs) on small enumerable families, and does a design-specific quantity explain the gap? Cutoff: `ae5b8c1a`; `docs/P15_GATE.md` §271(a)–(e) L42–L49; `src/torchoed/solvers/compound.py` (`compound_design` L42, `_eval_dae` L455–L463, `round_compound_design` L466, `integer_front_bound` L489); audit `papers/L10/AUDIT.md` (`31dc1772`).

## 2. Method
Objectives follow `_eval_dae` (`compound.py` L459–L460): $\ell_D(M)=\frac{1}{p}\log\det M$, $\ell_A(M)=-\log\operatorname{tr}(M^{-1})$ (maximised). For $\Lambda=\{0,0.1,\dots,1\}$ (11 weights), solve `compound_design` to gap $\le 10^{-10}$, form $u_\lambda=\Phi_\lambda(\xi_\lambda)+g_\lambda$, round each $\xi_\lambda$ via `round_compound_design` to get $\{r_j\}$, and compute $\delta$ via `integer_front_bound` and an independent formula. Enumerate all $n$-run compositions with $\lambda_{\min}(M)>10^{-12}$ via dense `slogdet`/`inv`; count non-dominated (`ND`) and unsupported `ND` (maximizing no weighted sum over 1001 weights). Compute $\delta_{\text{true}}=\max_{\eta}\min_j\|(\ell(\eta)-r_j)_+\|_\infty$ over all nonsingular $\eta$ and $d_{\text{eff}}$ over `ND` (distinct from two-sided efficient-boundary Hausdorff distance; here $d_{\text{eff}}=\delta_{\text{true}}$ by monotonicity of $(\cdot)_+$).

## 3. Literature (reused from `papers/L10/AUDIT.md` §1–§2; metadata/abstracts verified; full texts unread)
- **Bokrantz (2013)**, *Phys. Med. Biol.* 58(11), 3501–3516, DOI `10.1088/0031-9155/58/11/3501`; **Lu, Anderson-Cook & Robinson (2011)**, *Technometrics* 53(4), 353–365, DOI `10.1198/TECH.2011.10087`; **Cao, Smucker & Robinson (2015)**, *JSPI* 160, 60–74, DOI `10.1016/j.jspi.2014.12.004`.
- **Lammel, Küfer & Süss (2024)**, *Math. Methods Oper. Res.* 100, 321–350, DOI `10.1007/s00186-024-00870-3` (additive $\varepsilon$-indicator for mixed-integer convex fronts); **Klamroth, Lacour & Vanderpooten (2015)**, *EJOR* 245(3), 767–778, DOI `10.1016/j.ejor.2015.03.031` (local upper bounds in discrete MOO).
- **Pukelsheim & Rieder (1992)**, *Biometrika* 79(4), 763–770, DOI `10.1093/biomet/79.4.763` (efficient rounding of approximate designs).

## 4. Results (`probe.py` commit `fc8ccdd7`, wall `164.3743 s`, CPU `1312.875 s`)
Host: Windows-11, AMD Ryzen 7 4800H, Python `3.14.6`, torch `2.15.0+cpu`. F2 reports mean counts and medians over instances with $\ge 1$ rounded design (`48/50` at $n=4$, `2` failed all 11 $\lambda$ due to support $S>n$; `50/50` at $n=6$).

| Family | $n$ | #designs | #ND | #unsupported | $\delta$ (§271(c)) | $\delta_{\text{true}}$ | $d_{\text{eff}}$ | $\delta/\delta_{\text{true}}$ (cnt $\ge 3$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| F1 | 3 | 1 | 1 | 0 | `0.117783` | `0.000000` | `0.000000` | $\infty$ |
| F1 | 4 | 3 | 1 | 0 | `0.056633` | `0.000000` | `0.000000` | $\infty$ |
| F1 | 5 | 6 | 2 | 0 | `0.089612` | `0.000000` | `0.000000` | $\infty$ |
| F1 | 8 | 21 | 2 | 0 | `0.045067` | `0.000000` | `0.000000` | $\infty$ |
| F2 (48/50) | 4 | `75.0` | `1.84` | `0.08` (4 tot) | `0.066830` | `1.11e-16` | `1.11e-16` | $\infty$ (`44/48`, 37 $\infty$) |
| F2 (50/50) | 6 | `381.0` | `2.78` | `0.58` (29 tot) | `0.056071` | `4.44e-16` | `4.44e-16` | $\infty$ (`39/50`, 26 $\infty$) |
| F3 (dup) | 3 | 2 | 1 | 0 | `None` (11/11 err) | `None` | `None` | failed ($S=4>n=3$) |

## 5. Oracles (all PASS)
- **O1 (§271(e) $\Phi$ values) PASS:** max error across continuous and $n\in\{3,4,5,8\}$ is `2.22e-16` ($\le 10^{-12}$).
- **O2 (validity $\delta\ge\delta_{\text{true}}$) PASS:** 0 violations across all F1 and F2 instances; min slack `0.002282`.
- **O3 (instrumentation) PASS:** max $|\delta_{\text{lib}}-\delta_{\text{own}}|=0.0$ ($\le 10^{-12}$).

## 6. Status Lines
- **PROVED:** §271(c) certifies $\ell(\eta)\le r_j+\delta(1,1)$ for all $n$-run designs including unsupported ones; $d_{\text{eff}}=\delta_{\text{true}}$ for additive downward-set coverage.
- **OBSERVED:** $\delta/\delta_{\text{true}}\ge 3$ holds on `44/48` (91.7%) of F2 at $n=4$ and `39/50` (78.0%) at $n=6$, with `37/48` and `26/50` having $\delta_{\text{true}}\approx 0$ (rounded designs already cover the exact $n$-run front, including most of the 33 unsupported designs). On F3 (duplicated $x=1$, $n=3$), symmetric weight splitting gives $S=4>n=3$ so `round_compound_design` fails on all 11 $\lambda$.
- **CONDITIONAL:** Float64 evaluations (not outward-rounded); F2 `randn` instances are host-specific (Windows torch `2.15.0+cpu`). Exact ties in efficient rounding make the designs at hand host-dependent even for F1: at $n=5$, $\lambda=0$, $3.5\,w=(0.875,1.75,0.875)$ leaves a three-way tie for the last run. An independent Linux x86-64 re-run (Python `3.13.18`, torch `2.16.0`; Architect review of `c4bd0aa8`) gives F1 $n=5$ $\delta_{\text{true}}=0.048790$ (ratio `1.84`), F2 unsupported totals `5` ($n=4$) and `28` ($n=6$) and F2 $n=6$ mean #ND `2.76`; every other reported value agrees to $\le 10^{-15}$.

## 7. Decision: **DEFER**
Although $\delta/\delta_{\text{true}}\ge 3$ holds on $>75\%$ of F2, the looseness is not a design-specific phenomenon: it is the generic **continuous-to-integer relaxation gap** $u_\lambda-\max_{|k|=n}\Phi_\lambda(k/n)>0$ shared by every continuous-relaxation MOO outer bound (Lammel et al. 2024), so L10 stays **DEFER**red. **Follow-up (optional, falsifiable):** deduplicate identical candidate rows before `efficient_rounding` (fixes F3), or test whether integer-tightened $u_\lambda^{(n)}$ bounds cut F2 $\delta$ by $>2\times$ when $\delta_{\text{true}}>0$.
