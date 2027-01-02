# P13 / L08 — KL-Ball Common-Prior Mixed-Design Regret vs Pinsker TV (#2638 + A1)

## Decision
- **Pre-registered decision (2-design 5-point grid):** **`KL-MATTERS`** (OBSERVED / CONDITIONAL on float64 libm brackets).
  - Oracles O1–O4 all **PASS**; UNRESOLVED pairs on the 5-point grid = `0/332` (`0.00% <= 1%`).
  - Every $\rho$ in the 5-point grid `{0.01, 0.03, 0.1, 0.3, 1.0}` has `>= 20` eligible pairs (min `26` at $\rho = 0.01$), and the KL material fraction among eligible pairs is `>= 50%` at every $\rho$ (range `69.79%` to `80.77%`; overall `248/332 = 74.70%` of eligible, `248/750 = 33.07%` of all pairs; `84/150` seeds with `>= 1` material $\rho$).

## Question
Does the common-prior mixing gain observed under TV balls in #2604 (`MIXING-MATTERS`) survive under KL balls $I_{\mathrm{KL}}(\rho) = \{\pi \in \Delta_K : \mathrm{KL}(\pi \| \pi_0) \le \rho\}$ on the frozen $K = 3$ instances, and how does it compare with the Pinsker-matched TV ball $r(\rho) = \min(1, \sqrt{\rho/2})$?

## Inputs and Method
- **Frozen 2-design set:** 150 $K = 3$ instances (`seeds 34400..34549`) imported via `importlib` from `reports/p13-l08-multistate-rankings/probe.py`, with nondominated rule pruning and costs from #2604.
- **3-design extension:** 50 $K = 3$ instances (`seeds 36000..36049`) with a third design drawn via `rand_lik` as in #2604.
- **KL radii:** 5-point grid $\rho \in \{0.01, 0.03, 0.1, 0.3, 1.0\}$, plus per-instance $\rho_{\mathrm{full}} = \log(1/\min_k \pi_{0,k})$ (whole simplex).
- **TV reference (CONDITIONAL):** matched Pinsker radius $r(\rho) = \min(1, \sqrt{\rho/2})$ ($r = 1$ for $\rho_{\mathrm{full}}$) evaluated by the imported §353 LP oracle from `reports/p13-l08-mixed-regret/probe.py`.
- **Math (§359, PROVED; numerical brackets CONDITIONAL):** per-branch convex dual $\sigma_\rho(v_\lambda - a_{ej})$ (SLSQP + exact 1D $\eta$-minimisation + $\eta = 0$ LP check) for upper bounds; KL-repaired primal priors $p' = \alpha p + (1-\alpha)\pi_0$ (with conservative float64 $\bar{D}$ margin) for lower bounds; §359(e) closed-form gain bracket propagation for $D = 2$; §359(c) cutting plane with §353(b) master LP (cap 50 iterations, stop $U - L \le 10^{-8}$) for $D = 3$. Float64 libm evaluation without directed rounding is **CONDITIONAL**, not an outward-rounded certificate.

## Per-$\rho$ Results (2-Design Frozen Set, $N = 150$ Instances per $\rho$, OBSERVED / CONDITIONAL)

| $\rho$ | $r(\rho)$ | KL elig | KL mat (elig) | KL mat (all) | KL unres | KL med $g$ | KL max $g$ | TV elig | TV mat (elig) | TV mat (all) | TV med $g$ | TV max $g$ | Joint elig | KL > TV | KL = TV | KL < TV | Cmp unres |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.01` | 0.0707 | 26 | 21/26 (80.77%) | 21/150 (14.00%) | 0 | 0.1555 | 0.4637 | 30 | 25/30 (83.33%) | 25/150 (16.67%) | 0.1478 | 0.4994 | 26 | 14 | 0 | 12 | 0 |
| `0.03` | 0.1225 | 37 | 27/37 (72.97%) | 27/150 (18.00%) | 0 | 0.1229 | 0.4924 | 47 | 36/47 (76.60%) | 36/150 (24.00%) | 0.1361 | 0.4762 | 37 | 23 | 0 | 14 | 0 |
| `0.1` | 0.2236 | 72 | 58/72 (80.56%) | 58/150 (38.67%) | 0 | 0.1297 | 0.4990 | 80 | 60/80 (75.00%) | 60/150 (40.00%) | 0.1471 | 0.4973 | 72 | 40 | 2 | 30 | 0 |
| `0.3` | 0.3873 | 96 | 67/96 (69.79%) | 67/150 (44.67%) | 0 | 0.1340 | 0.4901 | 98 | 73/98 (74.49%) | 73/150 (48.67%) | 0.1367 | 0.4908 | 96 | 50 | 12 | 34 | 0 |
| `1` | 0.7071 | 101 | 75/101 (74.26%) | 75/150 (50.00%) | 0 | 0.1466 | 0.4976 | 101 | 76/101 (75.25%) | 76/150 (50.67%) | 0.1530 | 0.4956 | 101 | 8 | 86 | 7 | 0 |
| `rho_full` | 1.0000 | 101 | 76/101 (75.25%) | 76/150 (50.67%) | 0 | 0.1530 | 0.4956 | 101 | 76/101 (75.25%) | 76/150 (50.67%) | 0.1530 | 0.4956 | 101 | 0 | 101 | 0 | 0 |

- **Grid totals ($\rho \in \{0.01, 0.03, 0.1, 0.3, 1.0\}$, `750` pairs):** KL eligible `332/750`, KL material `248/332` (`74.70%` of eligible, `248/750 = 33.07%` of all), KL UNRESOLVED `0`; seeds with `>= 1` material $\rho$: `84/150`.
- **Note on A1 (CONDITIONAL TV comparisons):** Pinsker inclusion $I_{\mathrm{KL}}(\rho) \subset I_{\mathrm{TV}}(r(\rho))$ orders regret values ($W_{\mathrm{KL}} \le W_{\mathrm{TV}}$), not relative gains $g$. On jointly eligible pairs at $\rho \in \{0.01, 0.03, 0.1, 0.3\}$, KL relative gain exceeds the matched TV gain more often than it falls below (`14` vs `12`, `23` vs `14`, `40` vs `30`, `50` vs `34`, with `0` UNRESOLVED comparisons at tolerance `1e-8`). Eligibility also differs across $\rho$, so both eligible-fraction and all-pair-fraction material rates are reported above.

## 3-Design Extension (50 Instances $\times$ 5 Grid $\rho = 250$ Pairs, OBSERVED / CONDITIONAL)
- Eligible: `151/250`; material: `129/151` (`85.43%` of eligible, `129/250 = 51.60%` of all); UNRESOLVED: `3` (cutting-plane 50-iteration cap hits: `2`).
- Pairwise surrogate gap $(H^* - G^*)/H^*$: strictly positive ($H^*_L - G^*_U > 10^{-9}$) on `12/250` pairs; median midpoint `-1.548e-13` (zero within bracket width), max `0.124619`.

## Oracles (O1–O4)
- **O1 (§359(d) witness):** **PASS** — max error across $\rho = 0.01$ (`0.00e+00`), $\rho = 0.1$ (`1.50e-13`), $\rho = \log 2$ $G^*$ (`2.08e-16`) and $H^*$ (`5.83e-16`) is `1.50e-13 <= 1e-8`.
- **O2 (bracket validity & 30-digit mpmath KL repair):** **PASS** — `lu_viol = 0`, `mp30_viol = 0` (checked on top 20 largest KL values and top 20 closest to $\rho$); `max_width = 8.754e-08`, `p95_width = 2.285e-12`.
- **O3 (Pinsker containment $W_{\mathrm{KL}} \le W_{\mathrm{TV}} + 10^{-9}$):** **PASS** — `0` violations across all 900 pairs.
- **O4 (whole simplex $\rho_{\mathrm{full}}$ vs TV $r = 1$):** **PASS** — `0` violations, `max_err = 6.910e-13 <= 1e-6`.

## Provenance
- **Measured `probe.py` git SHA:** `72d6f1651e3fc3c002a81ce96a0ca1cf8d3fdd0c` (`248` lines `<= 265`).
- **Runtime:** wall `835.1116 s`, summed CPU `829.0312 s` (`<= 30 min`).
- **Host:** `Windows-11-10.0.26300-SP0` / `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, SciPy `1.18.1`, mpmath `1.3.0`.

## Next Question Unlocked
Under `KL-MATTERS`, the next step unlocked by #2638 is a `src/` option `mixed_regret_design(ambiguity="kl")` implementing §359 with its certified bracket.
