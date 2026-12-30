# P8 / L05 Research Probe: Paired Common-Probe Log-Det Difference Certificates for Design Regret

## 1. Question & Inputs
For a predetermined finite family of $N=50$ designs ($k=8$ sensors from $m=80$, $n=50$, float64 CPU), does a **paired, common-probe** Rademacher estimate of $D_j = T(w_j) - T(w_0)$ certify regret $\max_j T_j - T_{\hat j} \le \varepsilon$ at level $\delta=0.05$ with $\le 0.5\times$ the probes of absolute union certificates?
- **B1, B2**: frozen random $k=8$ families verbatim from `reports/p8-l05-selection-coverage/probe.py` (seeds 5051/5052 and 5053/5054).
- **B1s, B2s**: one-sensor swap neighbourhoods of $w_0$ (seeds `7001..7049` and `7101..7149`).
- $\delta = 0.05$, $\varepsilon \in \{0.5, 0.1\}$, $R = 2000$ replications (probe seeds `8000..9999`), empirical cap $s_{\text{cap}} = 20\,000$.

## 2. Method & Classical Facts
- **F1** (Hutchinson 1990; Avron & Toledo 2011, Lemma 1): $\mathbb{E}[z^\top A z] = \operatorname{tr} A$, $\operatorname{Var}(z^\top A z) = 2(\|A\|_F^2 - \sum_i A_{ii}^2) \le 2\|A\|_F^2$.
- **F2** (Bhatia 1997, Ch. VII; Kittaneh 1985): $\|\Delta_j\|_F = \|\log(I+H_j)-\log(I+H_0)\|_F \le \|H_j-H_0\|_F = S_j$, with $S_j$ evaluated on the small-side Gram matrix of $\operatorname{supp}(w_j-w_0)$ (rank $\le 16$).
- **F3** (Chebyshev + union): $\max_{j\ge 1}|\hat D_j - D_j| \le \varepsilon/2$ implies regret $\le \varepsilon$; common probes require no independence.
- Probe counts: `s_union_cheb` $= \lceil 8N\max_j\|A_j\|_F^2/(\delta\varepsilon^2)\rceil$ (oracle Frobenius), `s_union_bern` (§228(b) Rademacher with $\eta=\varepsilon/(2\max_j T_j)$, $\hat r$ from $\Lambda=\operatorname{tr} H_j$), `s_pair_oracle` $= \lceil 8(N-1)\max_j\|\Delta_j\|_F^2/(\delta\varepsilon^2)\rceil$, `s_pair_surr` $= \lceil 8(N-1)\max_j S_j^2/(\delta\varepsilon^2)\rceil$, headline ratio $\rho = s_{\text{pair,surr}} / \min(s_{\text{union,cheb}}, s_{\text{union,bern}})$.
- Quadratic forms are exact (rank $\le 16$); Lanczos quadrature error is a separate deterministic term (§198(b)) and is not part of this probe.

## 3. Literature
- Hutchinson (1990), *Comm. Statist. Simul. Comput.* 19(2), 433–450; Avron & Toledo (2011), *J. ACM* 58(2), Art. 8; Roosta-Khorasani & Ascher (2015), *Found. Comput. Math.* 15(5), 1187–1212; Cortinovis & Kressner (2022), *Found. Comput. Math.* 22(3), 875–903 (indefinite trace estimation); Meyer et al. (2021), *SOSA 2021* (Hutch++); Howard et al. (2021), *Ann. Statist.* 49(2), 1055–1080; Bhatia (1997), *Matrix Analysis*, Ch. VII; Kittaneh (1985).
- Common-random-number variance reduction is classical (Glasserman, *Monte Carlo Methods in Financial Engineering*, 2004, §4.2); this probe measures it for log-det regret certificates with no novelty claim.

## 4. Results (`probe.py` commit `3e2f2463`, wall `177.3401 s`, CPU `1413.9844 s`)
Host: `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`, scipy `1.18.1`.

### Norm Summary
| Family | $T_{\min}$ | $T_{\max}$ | $\max\|A_j\|_F$ | $\max\|\Delta_j\|_F$ | $\max S_j$ | Median $S_j/\|\Delta_j\|_F$ |
|---|---:|---:|---:|---:|---:|---:|
| B1 | `47.7377` | `50.3372` | `17.8259` | `23.0740` | `2103.40` | `87.03x` |
| B2 | `62.5227` | `68.5654` | `24.3649` | `26.0494` | `31211.55` | `1073.08x` |
| B1s | `47.8644` | `49.0186` | `17.3787` | `8.8742` | `943.44` | `79.78x` |
| B2s | `65.1631` | `68.7560` | `24.4216` | `11.8548` | `16254.35` | `903.14x` |

### Probe Counts, Headline Ratios $\rho$, and Empirical Checks (capped at $s=20\,000$)
| Family | $\varepsilon$ | `s_union_cheb` | `s_union_bern` | `s_pair_oracle` | `s_pair_surr` | $\rho$ | Oracle/$\min$ | Capped miss $|\hat D-D|>\varepsilon/2$ (95% CI) | Capped regret $>\varepsilon$ | Median SD ratio ($\hat D/\hat T$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| B1 | `0.5` | `10,168,402` | `4,936,540` | `16,696,320` | `138,746,280,348` | `28105.98` | `3.382` | `99.25%` (`[98.77,99.58]`) | `0.00%` | `1.331x` |
| B1 | `0.1` | `254,210,034` | `123,291,046` | `417,407,990` | `3,468,657,008,682` | `28133.89` | `3.386` | `100.00%` (`[99.82,100.00]`) | `3.15%` | `1.331x` |
| B2 | `0.5` | `18,996,755` | `9,156,100` | `21,280,076` | `30,549,691,766,532` | `3336539.77` | `2.324` | `99.75%` (`[99.42,99.92]`) | `0.00%` | `1.336x` |
| B2 | `0.1` | `474,918,857` | `228,735,728` | `532,001,878` | `763,742,294,163,282` | `3338972.45` | `2.326` | `100.00%` (`[99.82,100.00]`) | `0.00%` | `1.336x` |
| B1s | `0.5` | `9,664,576` | `4,681,446` | `2,469,627` | `27,912,804,034` | `5962.43` | `0.528` | `9.00%` (`[7.78,10.34]`) | `0.00%` | `0.531x` |
| B1s | `0.1` | `241,614,394` | `116,916,902` | `61,740,662` | `697,820,100,831` | `5968.51` | `0.528` | `100.00%` (`[99.82,100.00]`) | `7.25%` | `0.531x` |
| B2s | `0.5` | `19,085,268` | `9,207,060` | `4,407,207` | `8,285,430,342,910` | `899899.68` | `0.479` | `36.20%` (`[34.09,38.35]`) | `0.00%` | `0.621x` |
| B2s | `0.1` | `477,131,688` | `230,009,259` | `110,180,153` | `207,135,758,572,727` | `900554.00` | `0.479` | `100.00%` (`[99.82,100.00]`) | `7.85%` | `0.621x` |

## 5. Oracles
- **O1 (PASS):** B1 max $|\Delta T|$ = `8.24e-13`, B2 max $|\Delta T|$ = `3.79e-12` (both $\le 10^-9$; same Windows torch 2.15.0+cpu host).
- **O2 (PASS):** F1 variance vs $10^5$ Rademacher draws ($j=1$): B1 `0.44%`, B2 `0.50%`, B1s `1.14%`, B2s `0.83%` (all $\le 3\%$).
- **O3 (PASS):** F2 $\|\Delta_j\|_F \le S_j + 10^{-10}$ holds for every $j$ in all 4 families: $\max(\|\Delta_j\|_F - S_j)$ = B1 `-1501.69`, B2 `-16612.25`, B1s `-493.83`, B2s `-4571.83`.
- **O4 (CAPPED / NOT_RUN at uncapped `s_pair_surr`):** Every `s_pair_surr` exceeds `20,000` (minimum `27,912,804,034`), so all 8 empirical runs were capped at `s = 20,000`, where the Chebyshev guarantee at `s_pair_surr` does not apply; capped miss rates are reported in the table above.

## 6. Status Lines
- **PROVED:** F1–F3 hold for any finite family of designs with common Rademacher probes (classical Hutchinson variance, Frobenius 1-Lipschitzness of $\log(I+\cdot)$, Chebyshev + union bound).
- **OBSERVED:** Common probes cut empirical difference SD to `0.531x` (B1s) and `0.621x` (B2s) of absolute SD on one-sensor swap neighbourhoods (vs `1.331x`/`1.336x` on random B1/B2), and oracle paired counts reach `0.528x` (B1s) and `0.479x` (B2s) of `s_union_bern`. However, the computable surrogate $S_j = \|H_j - H_0\|_F$ exceeds $\|\Delta_j\|_F$ by median `79.78x`–`1073.08x`, driving $\rho \in [5962.43, 3338972.45]$.
- **CONDITIONAL:** Exact-rank quadratic forms omit deterministic Lanczos quadrature error (§198(b)); B1/B2 `randn` instances are host-specific (Windows torch `2.15.0+cpu`).

## 7. Decision: **NO-GO**
Falsification rule requires $\rho \le 0.5$ on both B1s and B2s at both $\varepsilon$; observed $\rho$ is `5962.43`/`5968.51` (B1s) and `899899.68`/`900554.00` (B2s). **Dominant factor:** surrogate looseness $S_j / \|\Delta_j\|_F$ (`80x`–`1073x` in norm, squared in probe count) overwhelmingly dominates, because $\log(1+x)$ has slope $1$ only at $0$ whereas $H_j$ has eigenvalues $O(10^2\text{--}10^4)$; secondarily, the Chebyshev $N-1$ union factor leaves even `s_pair_oracle / s_union_bern` at `0.479`–`0.528` on swaps. **Next question:** can a computable spectrum-aware bound on $\|\log(I+H_j)-\log(I+H_0)\|_F$ paired with a sub-exponential (Bernstein/Hanson–Wright) tail on $z^\top\Delta_j z$ close the surrogate gap (companion `[Math]` #2493)?
