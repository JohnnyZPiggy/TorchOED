# P8 / L09 Research Probe: Exact Rational Sturm Witness for §244(b)
## 1. Statement
In the notation of `docs/P8_GATE.md` §244(a) ($c=\cos\omega\in[-1,1]$, $D(c)=|F(e^{i\omega})|^2>0$, $d(\omega)=N(c)/D(c)^2$), given exact rational polynomials $N, D\in\mathbb{Q}[c]$ and $U\in\mathbb{Q}$, decide exactly whether $P_U(c):=U D(c)^2 - N(c)\ge 0$ on $[-1,1]$ (including repeated interior and endpoint roots). If accepted, $U\ge\max_{[-1,1]}N/D^2=\max_\omega d(\omega)$. We compare against the float64 rule (`_continuum_max_d`, `src/torchoed/solvers/input_design.py:164-211`) on predeclared first-order OE cases A–D ($b=(1), f=(-4/5), D=41/25-8c/5$).
## 2. Prior work first
- **Sturm's theorem (1829):** classical exact real-root counting for square-free polynomials; standard textbook material.
- **Descartes / Bernstein root isolation:** G. E. Collins & A. G. Akritas, *Polynomial Real Root Isolation Using Descartes' Rule of Signs*, Proc. SYMSAC '76, pp. 272–275 (1976; full text `not read`, metadata verified); F. Rouillier & P. Zimmermann, *Efficient isolation of polynomial's real roots*, J. Comput. Appl. Math. 162(1), 33–50 (2004, doi:10.1016/j.cam.2003.08.015; full text `not read`, metadata verified).
- **Interval positivity & rational SOS:** V. Powers & B. Reznick, *Polynomials that are positive on an interval*, Trans. AMS 352(10), 4677–4692 (2000, doi:10.1090/S0002-9947-00-02595-2; full text `not read`, metadata verified); H. Peyrl & P. A. Parrilo, *Computing sum of squares decompositions with rational coefficients*, Theor. Comput. Sci. 409(2), 269–281 (2008; full text `not read`, metadata verified). **Novelty classification:** Exact Sturm/Bernstein nonnegativity tests on $[-1,1]$ and the Kiefer–Wolfowitz / §244(b) sensitivity bound are **not novel**; this probe tests only the engineering feasibility and limits of closing the §244(b) gap in stdlib `fractions`.
## 3. Method
Given $P=P_U\in\mathbb{Q}[c]$, accept if $P\equiv 0$ and reject immediately if $P(\pm 1)<0$. Otherwise compute $g=\gcd(P,P')$ and the square-free part $q=P/g$ (same distinct roots as $P$), divide out $(c\pm 1)$ if roots, and build the primitive integer-scaled Sturm sequence of $q$ (positive scaling preserves all signs). By Sturm's theorem, $V(l)-V(r)$ counts the distinct roots of $q$ in $(l,r)$ whenever $q(l),q(r)\neq 0$; rational bisection isolates every interior root into disjoint intervals (deflating any exact rational midpoint root $m$ and returning `REJECT` early if $P(m)<0$). Because $P$ is continuous and nonzero on each open gap between consecutive distinct roots (and between $\pm 1$ and the outermost roots), $P$ has constant strict sign on each gap; therefore $P\ge 0$ on $[-1,1]$ iff $P(\pm 1)\ge 0$ and $P(x)\ge 0$ at one rational sample strictly inside each gap. For Case D, `float_rule_poly` is a 17-line torch float64 replica of `_continuum_max_d` L187–211 applied directly to $(N,D)$.
## 4. Results
Run on `git_sha=da0029a63221025af0276a054c21fa35d5a69b69` (Python 3.14.6, torch 2.15.0+cpu, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD [Ryzen 7 4800H], total wall `0.1229 s`, summed CPU `0.7812 s`). All 4 float witnesses $U_f$ (and all inflated witnesses) are rigorously `ACCEPT`ed in 0 bisection steps ($\le 0.36$ ms, $\le 117$ bits; 0 `REJECT`, 0 `UNRESOLVED`), while sub-optimal oracle witnesses are `REJECT`ed with exact rational counterexamples. Case C's rational instance is built from the host's float64 inverse, so U_f and N for C are host-dependent; the serialized exact strings in `results.json` define the instance that was checked. **Oracles:** O1 (A: $U=1$ ACCEPT; $1-2^{-50}$ REJECT at $c=1$, 0 steps, 61 bits, 0.063 ms) **PASS**; O2 (B: $U=650$ ACCEPT; $650-2^{-40}$ REJECT at $c=1$, 0 steps, 61 bits, 0.060 ms) **PASS**; O3 (D: $U=2$ ACCEPT; $2-2^{-70}$ REJECT at $c=1073741823/1073741824=e$, 31 steps, 83 bits, 1.940 ms) **PASS**; O4 (C exact $N/D^2$ vs `_oe_gamma` at 5 Chebyshev points: max rel err `3.397e-16` $\le 10^{-12}$) **PASS**.
| Case | Witness $U$ | $U$ (float64) | Verdict (witness $c$) | Steps | Max bits | Wall (ms) |
|---|---|---|---|---:|---:|---:|
| A | `exact` | 1.0 | ACCEPT (—) | 0 | 10 | 0.356 |
| A | `U_f` | 1.0000000000000004 | ACCEPT (—) | 0 | 63 | 0.360 |
| A | `U_f*(1+2^-52)` | 1.0000000000000007 | ACCEPT (—) | 0 | 113 | 0.350 |
| A | `U_f*(1+2^-40)` | 1.00000000000091 | ACCEPT (—) | 0 | 101 | 0.348 |
| A | `U_f*(1+2^-30)` | 1.000000000931323 | ACCEPT (—) | 0 | 93 | 0.344 |
| B | `exact` | 650.0 | ACCEPT (—) | 0 | 15 | 0.267 |
| B | `U_f` | 650.0000000000007 | ACCEPT (—) | 0 | 64 | 0.348 |
| B | `U_f*(1+2^-52)` | 650.0000000000008 | ACCEPT (—) | 0 | 116 | 0.343 |
| B | `U_f*(1+2^-40)` | 650.0000000005919 | ACCEPT (—) | 0 | 104 | 0.341 |
| B | `U_f*(1+2^-30)` | 650.0000006053604 | ACCEPT (—) | 0 | 89 | 0.351 |
| C | `U_f` | 1.9999999999999993 | ACCEPT (—) | 0 | 72 | 0.341 |
| C | `U_f*(1+2^-52)` | 1.9999999999999998 | ACCEPT (—) | 0 | 117 | 0.354 |
| C | `U_f*(1+2^-40)` | 2.000000000001818 | ACCEPT (—) | 0 | 105 | 0.343 |
| C | `U_f*(1+2^-30)` | 2.0000000018626443 | ACCEPT (—) | 0 | 90 | 0.351 |
| D | `exact` | 2.0 | ACCEPT (—) | 0 | 60 | 0.228 |
| D | `U_f` | 2.0000000000000067 | ACCEPT (—) | 0 | 64 | 0.337 |
| D | `U_f*(1+2^-52)` | 2.000000000000007 | ACCEPT (—) | 0 | 116 | 0.343 |
| D | `U_f*(1+2^-40)` | 2.0000000000018257 | ACCEPT (—) | 0 | 104 | 0.353 |
| D | `U_f*(1+2^-30)` | 2.000000001862652 | ACCEPT (—) | 0 | 93 | 0.342 |
## 5. Usefulness and limits
An accepted $U$ certifies **only** the scalar inequality $\max_{c\in[-1,1]} N(c)/D(c)^2 \le U$ for **exactly given rational** $(N,D)$. It does **not** certify the float64 Chebyshev interpolation of $N$ in `_continuum_max_d`, a feasible design's exact information matrix $M$ or inverse $A=M^{-1}$ (here taken as given rationals), enclosed dual factors, or singular estimability (§247); it is therefore **not** a machine-level design certificate.
## 6. Next question or STOP
**Next question:** Can exact or interval-arithmetic construction of $N(c)$ and $A=M^{-1}$ from rational design weights/frequencies (or enclosed dual vectors $Y$ in §245/§247) be paired with this sub-millisecond Sturm check to produce an end-to-end certified continuum efficiency lower bound for higher-order OE models ($n_b,n_f\ge 2$)?
