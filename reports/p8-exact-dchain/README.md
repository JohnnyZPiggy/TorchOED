# P8 / L09 Research Probe 2: Exact Rational §244 D-Efficiency Chain
## 1. Gap
`docs/P8_GATE.md` §244(b) proves $\mathrm{eff}(M)\ge p/\max_\omega d(\omega)$ with $d(\omega)=N(c)/D(c)^2$, but `_continuum_max_d` evaluates it in float64 without an interval enclosure. PR #2470 (`reports/p8-exact-witness/`) certified $UD^2-N\ge 0$ for given rational $(N,D)$ while building $N$ from a float64 inverse $A=M^{-1}$. This probe tests whether the full chain $(R,M,M^{-1},N,\text{Sturm})$ runs in exact `fractions.Fraction` arithmetic for rationalized OE designs with $n_b=n_f\in\{1,2,3\}$ (E1–E3).
## 2. Prior work (classical; no novelty claim)
The Kiefer–Wolfowitz equivalence theorem and the §244(b) concavity efficiency bound, Sturm's theorem and exact real-root isolation (cited in `reports/p8-exact-witness/README.md`), and validated numerics for optimal-design certificates in general are all classical. This probe makes no novelty claim; it measures exact rational feasibility, bit growth, and runtime.
## 3. Method
Using §244(a), $D(c)=|F(e^{-i\omega})|^2$ and $Q_{ik}(c)=\sum_{a,b}h_{i,a}h_{k,b}T_{|a-b|}(c)$ are built exactly in $\mathbb{Q}[c]$ via Chebyshev polynomials $T_k$, giving $R(c)=Q(c)/D(c)^2$. For rationalized inputs $c_j=\mathrm{Fraction}(\cos\omega_j)$ and $w_j$ ($\sum w_j=1$; E1 fixed at $c^*$, E2–E3 from `input_spectrum_refine`), exact Gauss–Jordan gives $A=M^{-1}$ and $\det M$, and $N(c)=\sum_{ik}A_{ik}Q_{ik}(c)$. `certify_nonneg` from `reports/p8-exact-witness/probe.py` (imported unchanged) tests $U D^2-N\ge 0$ on $[-1,1]$ for $U\in\{U_f, U_f(1+2^{-52}), U_f(1+2^{-40}), U_f(1+2^{-30})\}$, where $U_f$ is from float64 `_continuum_max_d` on the float64 inverse of the rational design's $M$.
## 4. Results (PASS)
Run from clean committed `probe.py` (`git_sha=8dd7dad42f1db284dc6c2ce74244e88124f9a5a4`, Python 3.14.6, torch 2.15.0+cpu, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD [Ryzen 7 4800H]; total wall `19.9747 s`, summed CPU `158.8125 s`, dominated by `input_spectrum_refine`; exact chains take 9–220 ms). All E1–E3 certify $\mathrm{eff}\ge p/U$ with $1-p/U\le 10^{-9}$ (**PASS**). E1 and E2 `REJECT` raw $U_f$ and $U_f(1+2^{-52})$ (float64 underestimates $\max d$) and `ACCEPT` at $U_f(1+2^{-40})$; E3 `ACCEPT`s $U_f$. E2–E3 designs from `input_spectrum_refine` are host-dependent (E3 has 5 atoms here vs 3 on Linux torch 2.16.0); the exact strings in `results.json` define the checked rational designs.
| Case | $p$ | Atoms | Smallest accepted $U$ | Certified bound $p/U$ | $1 - p/U$ | Steps | Bits ($A$ / $N$ / Sturm) | Wall (ms) | CPU (ms) |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| E1 | 2 | 1 | `U_f*(1+2^-40)` (`2.0000000000018168`) | `0.9999999999990916` | `9.084e-13` | 0 | 153 / 150 / 200 | 8.981 | 125.0 |
| E2 | 4 | 2 | `U_f*(1+2^-40)` (`4.000000000003653`) | `0.9999999999990867` | `9.133e-13` | 0 | 506 / 506 / 1953 | 18.427 | 125.0 |
| E3 | 6 | 5 | `U_f` (`6.000000000504013`) | `0.9999999999159979` | `8.400e-11` | 0 | 2824 / 2795 / 19256 | 219.778 | 1750.0 |
## 5. Oracles (all PASS)
- **O1 (construction) PASS:** max rel err of exact $R(c_j)$ vs `_oe_gamma` is `1.61e-15` (E1), `2.66e-14` (E2), `4.57e-14` (E3) ($\le 10^{-12}$); max rel err of $N/D^2$ vs float at 5 Chebyshev points is `1.19e-15` (E1), `4.05e-15` (E2), `1.07e-12` (E3) ($\le 10^{-10}$).
- **O2 (E1 closed form) PASS:** exact `Fraction` equality $\det R(c)=(1-c^2)/D(c)^4$ at the E1 atom.
- **O3 (efficiency sandwich) PASS:** E1 `0.9999999999990916 <= 0.9999999999999969` (§244(f)); E2 `0.9999999999990867 <= 0.9999999999999893` (§242(a)).
- **O4 (rejection) PASS:** E2 at $U=4(1-2^{-20})=1048575/262144$ is `REJECT`ed with exact witness $c=3457/4096$ (13 steps, 1819 bits).
## 6. Usefulness and limits
The certificate holds **only** for the rational design $(c_j,w_j)$ serialized in `results.json`; rationalized float atoms form a different design from the float64 one. It provides **no** interval enclosure of the float64 pipeline and makes **no** claim about L-/c-criteria (§245/§247). At $p=6$ with 5 atoms, Sturm coefficients reach 19,256 bits, showing rapid exact bit growth with model order and atom count.
## 7. Next question or STOP
**Next question:** Can a small-denominator rational approximation of $(c_j,w_j)$ (e.g., continued-fraction/dyadic truncation to 20–24 bits) keep $1-p/U\le 10^{-9}$ while cutting E3 Sturm bit length by $>2\times$, or can interval arithmetic enclose $M^{-1}$ and $N(c)$ directly for higher-order models and L-/c-criteria (§245/§247)?
