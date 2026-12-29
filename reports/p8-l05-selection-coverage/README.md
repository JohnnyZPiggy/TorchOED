# P8 / L05 Research Probe: Reused-Probe Log-Det Bracket Coverage Under Design Selection

## 1. Question & Evidence Cutoff
When a candidate design $\hat w=\arg\max_{j=0..N-1}\bar L_j(Z)$ is selected using the same Rademacher probes $Z$ that form the §198(c) stochastic log-det bracket, how large is the empirical miss rate compared to a fixed design, fresh probes after selection, and a union bound over all $N$ candidates? Cutoff: `ae5b8c1a`; `docs/P8_GATE.md` §198(b)–(c) L5–L12, §228 L73–L77; `src/torchoed/solvers/sensor.py` L189 (`sensor_logdet_bounds`). No overlap claim with deterministic L04, L07 maximin certificates, or L02.

## 2. Events & Method
For $T(w)=\log\det(I_n+\sigma^{-2}UD_wU^\top)$ and bracket $I_s(w;Z)=[\bar L_s(w;Z)/(1+\eta),\bar U_s(w;Z)/(1-\eta)]$:
- $E_{\text{fixed}}=\{T(w_0)\in I_s(w_0;Z)\}$; $E_{\text{sel}}=\{T(\hat w)\in I_s(\hat w;Z)\}$ with $\hat w=\arg\max_j \bar L_s(w_j;Z)$ (same $Z$); $E_{\text{fresh}}=\{T(\hat w)\in I_s(\hat w;Z_{\text{fresh}})\}$ ($Z_{\text{fresh}}\perp Z$); $E_{\text{union}}=\bigcap_{j=0}^{N-1}\{T(w_j)\in I_s(w_j;Z)\}$.
- Frozen cases B1 ($n=50,m=80,k=8,\sigma^2=0.1,\Gamma=I$, seeds 5051/5052+$j$) and B2 ($\Gamma=\mathrm{diag}(\mathrm{logspace}(0,-4,50)),\sigma^2=10^{-3}$, seeds 5053/5054+$j$), $N=50$, $\eta=0.1$, `lanczos_steps=10`, $s\in\{20,50,200\}$, $R=2000$ replications (seeds 6000+$r$, fresh 16000+$r$). Exact $T(w_j)$ by dense `slogdet`; Clopper–Pearson 95% CIs via `scipy.stats.beta`.

## 3. Literature (publisher metadata/abstracts verified; full texts unread)
- **Hutchinson (1990)**, *Comm. Statist. Simul. Comput.* 19(2), 433–450, DOI `10.1080/03610919008812866`: Rademacher trace estimator.
- **Avron & Toledo (2011)**, *J. ACM* 58(2), Art. 8, 8:1–8:34, DOI `10.1145/1944345.1944349`: sample-size bounds for implicit PSD trace estimators.
- **Roosta-Khorasani & Ascher (2015)**, *Found. Comput. Math.* 15(5), 1187–1212, DOI `10.1007/s10208-014-9220-1`: improved concentration bounds for trace estimation.
- **Ubaru, Chen & Saad (2017)**, *SIAM J. Matrix Anal. Appl.* 38(4), 1075–1099, DOI `10.1137/16M1104974`: stochastic Lanczos quadrature for $\operatorname{tr}(f(A))$.
- **Meyer, Musco, Musco & Woodruff (2021)**, *SOSA 2021*, 142–155, DOI `10.1137/1.9781611976496.16`: Hutch++ variance reduction.
- **Cortinovis & Kressner (2022)**, *Found. Comput. Math.* 22(3), 875–903, DOI `10.1007/s10208-021-09525-9`: trace bounds for indefinite matrices and log-determinants.
- **Howard, Ramdas, McAuliffe & Sekhon (2021)**, *Ann. Statist.* 49(2), 1055–1080, DOI `10.1214/20-AOS1991`: time-uniform confidence sequences.
- **Closest result:** Single-matrix trace concentration (Avron–Toledo, Roosta-Khorasani–Ascher, Ubaru–Chen–Saad, Cortinovis–Kressner) and anytime-valid sequences (Howard et al.) are standard; correcting post-selection reuse via sample splitting (fresh probes) or union bounds over finite candidate sets is elementary and already noted in §198(c).

## 4. Results (`probe.py` commit `f0d785aa`, wall `6.5323 s`, CPU `51.9844 s`)
Host: Windows-11, AMD Ryzen 7 4800H, Python `3.14.6`, torch `2.15.0+cpu`, scipy `1.18.1`. Certified probe counts at $\delta=0.05,\eta=0.1,N=50$: fresh-probe Chebyshev `4,000` (on $\hat w$ only) vs union-bound Chebyshev `200,000` (`0.020x`) and §228 Bernstein union `12,466` (`0.321x`).

| Case | $s$ | Fixed $w_0$ miss (95% CI) | Reuse $\hat w$ miss (95% CI) | Fresh $\hat w$ miss (95% CI) | Union-any miss (95% CI) |
|---|---:|---|---|---|---|
| B1 | 20 | `31.55%` (631/2000; `[29.52,33.64]`) | `97.45%` (1949/2000; `[96.66,98.10]`) | `32.35%` (647/2000; `[30.30,34.45]`) | `100.00%` (2000/2000; `[99.82,100.0]`) |
| B1 | 50 | `10.60%` (212/2000; `[9.28,12.03]`) | `81.15%` (1623/2000; `[79.37,82.84]`) | `10.50%` (210/2000; `[9.19,11.93]`) | `99.30%` (1986/2000; `[98.83,99.62]`) |
| B1 | 200 | `0.10%` (2/2000; `[0.01,0.36]`) | `4.00%` (80/2000; `[3.18,4.95]`) | `0.10%` (2/2000; `[0.01,0.36]`) | `7.10%` (142/2000; `[6.01,8.31]`) |
| B2 | 20 | `17.80%` (356/2000; `[16.15,19.55]`) | `92.25%` (1845/2000; `[90.99,93.38]`) | `16.95%` (339/2000; `[15.33,18.67]`) | `100.00%` (2000/2000; `[99.82,100.0]`) |
| B2 | 50 | `3.70%` (74/2000; `[2.92,4.62]`) | `47.00%` (940/2000; `[44.79,49.22]`) | `3.70%` (74/2000; `[2.92,4.62]`) | `83.00%` (1660/2000; `[81.28,84.62]`) |
| B2 | 200 | `0.00%` (0/2000; `[0.00,0.18]`) | `0.10%` (2/2000; `[0.01,0.36]`) | `0.00%` (0/2000; `[0.00,0.18]`) | `0.25%` (5/2000; `[0.08,0.58]`) |

## 5. Oracle Checks
- Exact $T(w_j)$ via dense `slogdet` (`B1`: `[47.7377, 50.3372]`, `B2`: `[62.5227, 68.5654]`). Because $\operatorname{rank}(H_j)\le k=8<\text{lanczos\_steps}=10$, fast exact-rank-$k$ evaluation matches `sensor_logdet_bounds` on $w_0$ ($r=0..4,s=20$) to max error `2.66e-12` (B1) and `9.28e-12` (B2).

## 6. Status Lines
- **PROVED:** Fresh probes $Z_{\text{fresh}}\perp Z$ restore the §198(c) $\ge 1-\delta$ guarantee conditionally on $\hat w$; a union bound at $\delta/N$ guarantees $P(E_{\text{union}})\ge 1-\delta$ simultaneously over all $N$ designs.
- **OBSERVED:** Reusing probes for argmax selection inflates miss rates dramatically (B1 $s=50$: `10.60%` $\to$ `81.15%`; B2 $s=50$: `3.70%` $\to$ `47.00%`; B1 $s=200$: `0.10%` $\to$ `4.00%`), whereas fresh probes match fixed-design coverage.
- **CONDITIONAL:** Empirical coverage is OBSERVED evidence, not a proof; B1/B2 `randn` instances are host-specific (Windows torch `2.15.0+cpu`).

## 7. Decision: **DEFER**
Although fresh-probe splitting cuts certified probes by `50x` vs Chebyshev union (`0.020x`) and `3.1x` vs §228 Bernstein union (`0.321x`), sample splitting and union bounds are elementary standard practice already stated in §198(c), with no new methodology beyond the cited trace-estimation and confidence-sequence literature. **Follow-up (optional, falsifiable):** none recommended for a standalone paper; enforce fresh probes after selection if an adaptive stochastic search loop is ever added to `src/`.
