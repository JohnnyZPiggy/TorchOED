# L14 — When Information-Based Data Selection Underperforms Random Sampling on Frozen Text Embeddings

**Working title:** *When Information-Based Data Selection Underperforms Random Sampling on Frozen Text Embeddings*

**Status:** M6 final technical revision and *Pattern Recognition Letters* submission package (`papers/L14/submission/`, Issue #2403, Scientist decision #2399; evidence cutoff `f50c806d`, M6 revision `903ce49c`). Maturity stays M6 pending human gate.

## Candidate claims (revised M6 scope)

1. **H1 (Identified failure regime):** On frozen embedding linear-probe classification (protocol v2, `SmolLM2-135M`), deterministic `logdet` and `diversity` lose to uniform random sampling across BANKING77, CLINC150, DBpedia-14, and LexGLUE LEDGAR at $k \in \{500, 2000\}$ (and `v_opt` on BANKING77 only, #1865). All D1–D4 diagnostic relationships are observational associations, not causal mechanisms; seed SEs on a fixed test split measure selection randomness only, not population uncertainty.
2. **H2 (Oracle class-quota control & negative repairs):** Neither unsupervised cluster quotas (`logdet_groups`, `lazy_groups`), an oracle ground-truth class-quota control (`logdet_cover`, `logdet_prop`; not a deployable unlabeled fix, supporting only that class proportions alone do not explain the failure), unit-norm rows (`logdet_unit`), nor a top-10% leverage cap (`logdet_cap`) closes the gap to random / stratified random sampling. Theorem `thm:coverage` (§287) is a pure-greedy bounded-noise result whose assumptions are not checked on real benchmarks and whose part (c) is not proved for protocol v2.
3. **H3 (Prospective D3/D4 diagnostic associations & backbone limits):** Pre-registered prospective tests ran on DBpedia-14 (`reports/s-rq1-prospective/summary.md`, #2273) and LexGLUE LEDGAR (`reports/s-rq1-prospective-3/summary.md`, #2294) under `SmolLM2-135M` (both P1/P2 HIT, P3 4/4 HIT), and on a second backbone `all-MiniLM-L6-v2` (`reports/s-rq1-backbone2/summary.md`, #2313: P1 2/4 MISS, P2 0/4 MISS, P3 5/8).

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / test path | Status |
|---|---|---|---|---|---|
| H1 | — | #1816 | `9c5e12a` | `reports/p14-w87/` (protocol v2 linear-probe head, BANKING77) | OBSERVED |
| H1 | §219 | #1865 | `31a6063` | `reports/p14-w87-v/summary.md` (`v_opt`: 0.2802 / 0.6036 vs `random` 0.4985 / 0.7258; rel $\|x\|^2$ 2.31–2.97×) | OBSERVED |
| H1, H3 | — | #2024 | `a616958` | `reports/s-rq1-diagnostics/summary.md` (BANKING77 & CLINC150, 3/4 sign-check hits; `logdet`-only D3 1.29–1.90×, D4 1.78–4.42×; `diversity` reaches D3 1.19×, D4 4.74×) | OBSERVED |
| H2 | §259 | #1848 | `59cede7` | `reports/p14-w87-groups/summary.md` (cluster quotas recover part of gap but still trail `random`: 0.3831 vs 0.4985; 0.6663 vs 0.7258) | OBSERVED (negative) |
| H2 | §287 | #2033 | `b37ba0a` | `reports/s-rq1-stratified/summary.md` (`logdet_prop` trails `strat_random` by 11.5–28.6 pp, $z = -33.72$ to $-49.95$; P2 0/4 MISS, P3 0/4 MISS) | PROVED (coverage limit); OBSERVED (negative repair) |
| H3 | — | #2273, #2294, #2313 | `75df8880`, `fdba0026`, `82ffe6eb` | `reports/s-rq1-prospective/`, `s-rq1-prospective-3/`, `s-rq1-backbone2/` (4/4 HIT on DBpedia-14 & LEDGAR under SmolLM2; P1 2/4 MISS, P2 0/4 MISS on all-MiniLM-L6-v2) | OBSERVED |

*Note:* Phase S RQ1 is defined in `docs/ROADMAP.md` (S2.1 with S3.4).

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** `[Math]` analysis connecting within-class leverage/norm amplification under linear-probe misspecification to downstream classification error (extending §287 beyond coverage loss, which saturates at $k = 2000$); decide whether to keep L14 separate from L15 or merge overlaps.
- **M3 (Complete draft):** Short LaTeX draft synthesizing the §287 coverage-limit theorem, the BANKING77/CLINC150 failure tables, the negative cluster- and class-quota repairs, and the honest D1–D4 diagnostic scope (including the D1 miss at $k = 2000$).
- **M4 (Reproducibility & verification):** Frozen protocol testing at least one additional embedding backbone or non-intent dataset (to rule out SmolLM2-135M-specific anisotropy), plus a pre-registered prospective test of D3/D4 as a pre-training failure warning (and comparing against norm-clipped or shrunk-leverage variants such as SLEV / TypiClust).

## M2 case — plausible distinct contribution

**Claim:** Unweighted deterministic `logdet` and `diversity` selection on frozen LLM embeddings loses to uniform random sampling across both intent benchmarks and two prospective non-intent benchmarks (DBpedia-14, LexGLUE LEDGAR), and on two prospective datasets (DBpedia-14, LexGLUE LEDGAR) with one frozen backbone (SmolLM2-135M), pre-registered norm/leverage diagnostics (D3/D4) flagged that failure before probe training (4/4 warnings on each; observational association).

**Closest prior work (from `AUDIT.md`):**
- **Item 3 — Ma, Mahoney & Yu (2015):** analyzes randomized importance-weighted leverage sampling in linear regression; does not study unweighted deterministic `logdet`/`diversity` multiclass selection or class-quota ablations.
- **Item 6 — Wang, Yang & Stufken (2019):** IBOSS selects extreme covariates assuming well-specified linear regression; does not test failure on frozen LLM embeddings or report D3/D4 warning diagnostics.
- **Item 12 — Hacohen, Dekel & Weinshall (2022):** documents low-budget active-learning failure via density/typicality on images; does not evaluate `logdet_prop` exact class quotas or prospective D3/D4 thresholds on text embeddings.

**Evidence:**
- Prospective DBpedia-14 test ([`reports/s-rq1-prospective/summary.md`](../../reports/s-rq1-prospective/summary.md), #2258, PR #2273, merge `75df8880`): P1 **HIT**, P2 **HIT**, P3 **4/4 HIT**; `logdet` −5.01 pp (`k=500`, D3 `1.26×`, D4 `1.72×`) and −3.40 pp (`k=2000`, D3 `1.21×`, D4 `1.59×`); `diversity` −9.79 pp (`k=500`, D3 `1.44×`, D4 `3.20×`) and −2.95 pp (`k=2000`, D3 `1.26×`, D4 `2.26×`).
- Prospective LexGLUE LEDGAR test ([`reports/s-rq1-prospective-3/summary.md`](../../reports/s-rq1-prospective-3/summary.md), #2284, PR #2294, merge `fdba0026`): P1 **HIT**, P2 **HIT**, P3 **4/4 HIT**; `logdet` −9.94 pp (`k=500`, D3 `1.45×`, D4 `2.43×`) and −8.22 pp (`k=2000`, D3 `1.32×`, D4 `1.95×`); `diversity` −10.96 pp (`k=500`) and −7.49 pp (`k=2000`); α = 0.01 (grid interior).
- Corrective test, negative ([`reports/s-rq1-normalized/summary.md`](../../reports/s-rq1-normalized/summary.md), #2285, PR #2292, merge `5c61a980`): `logdet` on unit-norm rows does not close the gap (P1 1/6 MISS, P2 5/6 MISS); its D3 ratio is < 1.2 in 6/6 cells (P3 HIT), so a low norm ratio alone does not remove the failure.
- Second corrective test, negative ([`reports/s-rq1-leverage-cap/summary.md`](../../reports/s-rq1-leverage-cap/summary.md), #2297, PR #2301, merge `c38197d0`): dropping the top 10 % leverage rows before `logdet` gives P1 **MISS** (1/8 cells within 2 pp of `random`), P2 **HIT** (8/8 better than `logdet`), P3 **HIT** (8/8 lower D4); the gap to `random` is 1.8–18.8 pp, so leverage outliers explain part, not all, of the failure.
- Second frozen backbone ([`reports/s-rq1-backbone2/summary.md`](../../reports/s-rq1-backbone2/summary.md), #2305, PR #2313, merge `82ffe6eb`): on all-MiniLM-L6-v2 the `logdet` gap to `random` is 8.39 / 6.40 pp on BANKING77 and 1.01 / 1.68 pp on LEDGAR (k = 500 / 2 000); P1 **MISS** (2/4 cells beyond 2 pp), P2 **MISS** (0/4 cells with the D3/D4 signature), so the size of the failure depends on the backbone.
- First-dataset RQ1 evidence cited above: [`reports/s-rq1-diagnostics/summary.md`](../../reports/s-rq1-diagnostics/summary.md) (#2024) and [`reports/s-rq1-stratified/summary.md`](../../reports/s-rq1-stratified/summary.md) (#2033).

**What is NOT yet shown:**
- D1 (class coverage) saturates at `k = 2000` (causing a 1/4 miss on the sign check in #2024).
- On DBpedia-14 (#2273), `alpha = 0.1` hit the top edge of the pre-registered grid, and initial feature-extraction CPU time was not recorded.
- Two frozen backbones (`SmolLM2-135M` and `all-MiniLM-L6-v2`) are tested; relationships are observational associations, the D3/D4 warning rule did not transfer to `all-MiniLM-L6-v2` (P2 0/4 MISS, P3 5/8), the unit-norm corrective selector failed (#2292), and the leverage-cap selector, although better than plain `logdet` in 8/8 cells, still trails `random` in 8/8 (#2301).

## Manuscript map

| Item in `main.tex` | Gate § / Report source | Math Issue | Status |
|---|---|---|---|
| Theorem 1 (coverage limit, random bound, accuracy) | `docs/P14_GATE.md` §287 (a)–(c) | #2017 | PASS |
| Remark 1 (worked oracle, 1-swap caveat, D1 saturation) | `docs/P14_GATE.md` §287 (d); `reports/s-rq1-diagnostics/summary.md` | #2017 | PASS / OBSERVED |
| Table 1 (BANKING77 & CLINC150 failure regime) | `reports/s-rq1-diagnostics/summary.md` (#2024); `reports/p14-w87-v/summary.md` (#1865) | — | OBSERVED |
| Section 5.1 cluster quotas | `reports/p14-w87-groups/summary.md` (#1848); `docs/P14_GATE.md` §259 | #1791 | OBSERVED (negative) |
| Table 2 (exact class quotas vs `strat_random`) | `reports/s-rq1-stratified/summary.md` (#2033) | — | OBSERVED (negative) |
| Table 3 (unit-norm & leverage-cap repairs) | `reports/s-rq1-normalized/summary.md` (#2292); `reports/s-rq1-leverage-cap/summary.md` (#2301) | — | OBSERVED (negative) |
| Table 4 (prospective DBpedia-14 & LEDGAR) | `reports/s-rq1-prospective/summary.md` (#2273); `reports/s-rq1-prospective-3/summary.md` (#2294) | — | OBSERVED |
| Table 5 (second backbone `all-MiniLM-L6-v2`) | `reports/s-rq1-backbone2/summary.md` (#2313) | — | OBSERVED |
| Table 6 (all pre-registered predictions) | all 7 `reports/s-rq1-*/summary.md` | — | VERBATIM |
| Table 7 (Appendix A provenance) | `docs/P14_GATE.md` §287 + 11 report summaries | #2017 | PASS / OBSERVED |
