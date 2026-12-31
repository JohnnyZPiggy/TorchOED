# Changelog

## Unreleased

- Archive the stand-alone manuscripts `papers/` → `report/` with unchanged blobs and open `paper/` as the sole flagship L18 workspace (Scientist decision 2026-12-31, relayed by the SCIENTIST DELEGATE, Issue #2399, 22:20 UTC; #2663).
- `sensor_logdet_bounds`: add optional two-pass Gram–Schmidt reorthogonalisation intersected with the overlap-aware §356(b) bracket (`reorth=True`, `radau_excluded`; #2643, P8/L05).
- `sensor_swap_search`: fixed-cardinality certified batch swap local search on `sensor_swap_bounds_batch` (§348, default `cg_tol=1e-8`; #2637, P8/L05).
- `mixed_regret_design`: common-prior mixed-design minimax regret over a TV ball (§353 cutting plane; #2610, P13/L08).
- `sensor_gap_bound`: add optional per-column safe screening (`screen=True`; §341(b), §351, #2593, P8/L04).
- `sensor_swap_bounds_batch`: shared-base Woodbury brackets for a batch of swaps with optional Nyström PCG (§348, #2591, P8/L05).
- `sensor_gap_bound`: add optional randomized Nyström PCG (`precond_rank`, `generator`) with unpreconditioned fallback on degenerate sketches (#2570, P8/L04).
- `sensor_logdet_bounds`: add per-probe adaptive Radau stopping (`quad_tol`, `lanczos_matvecs`; §337, #2527) and fix the singular-Jacobi lower Radau fallback (node `-2*term_tol`, else `0.0`).
- `sensor_swap_bounds`: certified positive-split bracket of a swap log-det difference (§338, #2514).
- Merge identical candidate rows and apply the §271(a) maximal-ρ rounding rule for `n < S` in `round_compound_design`, and record `reports/p15-l10-integer-headroom/` (P15, L10; #2490).
- Intersect the §198(d) residual and quadratic gradient intervals in `sensor_gap_bound`, and record `reports/p8-l04-library-quadratic/` (P8, L04; #2491).

## [0.12.0] — 2026-12-30

Pre-release candidate consolidating Phase S (RQ1–RQ3), P3/P5/P9/P11/P13/P14/P16/P17 gates §280–§333, and W25–W26 held-out checks (H69–H72) since 0.11.0: certified active-set maximin at `m = 10⁶` (`ratio_bound_certified` for D/A/I, lazy scans, safe screening), cubic/tangent-dual parameter-box bounds (`box_a_bound`, `box_affine_bound`, `box_maximin_design`), interior-point KL/Wasserstein robust designs, posterior-robust causal graph/effect policies (`torchoed.causal`), public submodule API freeze (#2006), and S5 manuscripts in `papers/` (six journal packages merged: L11, L07, L14, L01, L13, L12; L06 M5 draft; L02 M6 revision). Root `torchoed.__all__` stays at 146 exports (0 added, 0 removed), with 4 additive keyword updates and 1 default change (`kiefer_design(method="away")`, PR #2005); torch-only core.

- Correct gate §287(d): the worked-example accuracy gap is ≥ 0.2236688611525296 (exact 1641549081/7339193630); the earlier "≥ 0.2237" rounded a lower bound up (P14, L14).
- Record `reports/s-rq2-small-n-cert6/`: per-cell maximum of the five certified runs over the 600 frozen K = 3 cells, min ρ/r̂ 0.546528, median 0.995784, ρ ≤ r̂ + 3·se_r in 600/600; the targeted 2^18 §330 re-run of the 20 weakest D = 2 cells changed no cell by more than 1.39e-3 (P4 FAIL); P16, S RQ2, L11 (PR #2362, merge f50c806d).
- Add gate §333 (coupled quadratic outer bound and scenario inactivity certificate for standardized maximin A) and record `reports/s1-maximin-inactive-cert/`: safe on 180 random designs, but vacuous: 0/60 scenarios certified on S1-M2 A, min λ_min(M_k − R_k I)/λ_min(M_k) = −288; no src change (P3, S RQ3, L07; PR #2360, merge 89e02485).
- Add gate §331 (Gamma reduction of I(n) and box enclosures on the reduced space) and record `reports/s-rq2-small-n-cert5/`: D ∈ {4, 8} median ρ_cert/r̂ 0.679 → 0.977; R ≥ 4 cells keep the L_π/F bounds (P16, S RQ2, L11; PR #2353, merge 4d97791d).
- Record `reports/s1-cuda-i-seeded-profile/` (Tesla T4, 0.35 CU): S1-M2 CUDA maximin I with seeded wider local rounds, wall 40.20 → 26.48 s (0.659×); with §332 25.38 s (0.958×), 67 113 screened, certified; `_maximin_ratio_certified_i` is 42.3 % of the time outside `_maximin_locals` (wrapper timings; profiler NOT_RUN); P5, P11, S RQ3 (PR #2352, merge 8d6218b0).
- Compute §332 leverages only where the leverage term can still decide (`_maximin_screen_lev` takes a callable; mask unchanged): on S1-M2 A ℓ is computed for 6.80 % of the candidates, wall 1.082× → 1.021× of the pre-§332 run (AMD host); P5, S RQ3 (PR #2351, merge 3f998327).
- Add gate §330 (crossing-safe second-order relative cell enclosure of I(n)) and record `reports/s-rq2-small-n-cert4/`: contains the reference on 200/200 check cubes; Q4′ (ii) width 6.24e-2 → 6.44e-3 at 2^16 cells; at the reduced D = 2 budget 2^14 all 700 enclosures hit the budget, so tightness on the 600 cells is not yet shown; P16, S RQ2 (PR #2350, merge e6cb74f7).
- Record `reports/s1-cuda-i-active-locals/` (Tesla T4, 0.08 CU): S1-M2 CUDA maximin I with active-set local solves, wall 108.08 → 37.46 s (0.347×), `_maximin_locals` 81.46 → 16.55 s, certified; CUDA 0.169× the Colab 1-thread CPU run at the same SHA; P5, P11, S RQ3 (PR #2345, merge 13ce3310).
- Add gate §332 (κ-free leverage-based safe screening for finite-scenario maximin A and I) and `_maximin_screen_lev`, combined with the existing rules in `_maximin_active_set`; record `reports/s1-maximin-lev-screen/`: screened 0 → 6 711 on S1-M1 I and 0 → 70 372 (7.04 %) on S1-M2 A, certificates unchanged, S1-M2 A wall 1.070× (AMD host); P3, S RQ3 (PR #2344, merge e1ffbe1e).
- Seeded, wider active-set rounds for local I solves in `_maximin_locals` (seed from the previous scenario's support, expansion max(3·|S|, 256); certificate unchanged) and record `reports/s1-maximin-i-seeded-locals/`: S1-M2 `_maximin_locals` 114.98 → 80.66 s (0.701×), wall 182.29 → 115.56 s (0.634×), outer iterations 240 → 62, certified on S1-M1 and S1-M2; P5, S RQ3 (PR #2338, merge f2d098ee).
- Add gate §329 (prior-independent second-order relative cell enclosure away from density crossings) and record `reports/s-rq2-small-n-cert3/`: §329 (b) applies to 72.6 % of final D = 2 cells but leaves the 600-cell medians unchanged (D = 2 median relative width 0.002645, median ρ_cert / r̂ 0.757 at p = 1e-4); Q4′ (ii) width at 2^16 cells 8.56e-2 → 6.24e-2; P16, S RQ2 (PR #2336, merge 162430ff).
- Add gate §328 (second-order and relative cell enclosures of I(n)) and record `reports/s-rq2-small-n-cert2/`: §326 ∩ §328 median relative width at n_L on D = 2 cells 1.385 → 0.002645, median ρ_cert / r̂ at p = 1e-4 0.401 → 0.757, ρ_cert ≤ r̂ + 3·se_r in 600/600; P16, S RQ2 (PR #2323, merge 1dcde55e).
- Active-set local I solves in `_maximin_locals` for m > 2 000 (full-set certificate unchanged) and record `reports/s1-maximin-i-active-locals/`: S1-M2 `_maximin_locals` 167.56 → 114.85 s (0.685×), wall 0.874×, certified on S1-M1 and S1-M2; P5, S RQ3 (PR #2330, merge 80afc352).
- Add gate §327 (centred numerator, direct ratio bounds, gap threshold), use §327 (a) in `_maximin_screen_a_ev` and record `reports/s1-maximin-centred-screen/`: safe, but 0 candidates screened on S1-M1 I and S1-M2 A (K₊ minimum statistic 1 509–3 031); P3, S RQ3 (PR #2322, merge bc4420d1).
- Record `reports/s1-m2-i-phase-profile/`: on S1-M2 maximin I (CPU) `_maximin_locals` is 78.2 % of wall (200.1 of 255.8 s), the certified I ratio pass 7.2 %, all scan rounds 3.6 %; P5, S RQ3 (PR #2321, merge 47e05a57).
- Scalar-threshold candidate filter in `_lazy_a_scan` (a proven superset of the previous filter; identical weights) and record `reports/s1-a2-lazy-filter/`: S1-A2 filter 2.069 → 1.227 s, unprofiled wall 9.088 → 7.581 s (−16.6 %); P5, S RQ3 (PR #2320, merge 9999c164).
- Record `reports/s1-warm-lazy-i/` (Tesla T4, 0.29 CU): after the warm start, S1-M2 CUDA A `solve_sub` 16.16 → 6.01 s (iterations 181 → 70), certified ratio 0.999999257327; CPU I §324 lazy on/off on S1-M2 220.6 s vs 234.5 s (0.941×); P5, S RQ3 (PR #2314, merge 6ff243f0).
- Record `reports/s-rq1-backbone2/`: RQ1 on a second frozen backbone (all-MiniLM-L6-v2): `logdet` trails `random` by 1.0–8.4 pp on BANKING77 and LEDGAR (P1 2/4, P2 0/4, both MISS), smaller than on SmolLM2; S RQ1, P14 (PR #2313, merge 82ffe6eb).
- Add gate §326 (certified small-dimension enclosure of I(n), pairwise reference bounds, certified enumeration regret ratio) and record `reports/s-rq2-small-n-cert/`: median ρ_cert / r̂ at p = 1e-4 is 0.400 (0.311 in #2151), ρ_cert ≤ r̂ + 3·se_r in 600/600 cells; P16, S RQ2 (PR #2312, merge 891730b4).
- Add gate §325 (common-design transfer bound) and record `reports/s1-maximin-transfer-screen/`: §325 screening is safe (mask ⊇ library mask in 7/7 calls) but removes 0 candidates on S1-M1/S1-M2; P3, S RQ3 (PR #2311, merge 4dec8817).
- Record `reports/s1-a2-lazy-a-scan-profile/`: in the certified lazy A scan on S1-A2 the certification term is the largest part (1.936 s, 33.2 %; `_lazy_eps_rho` 1.549 s) and the candidate filter is the largest part the uncertified scan also pays (1.887 s, 32.4 %); P5, S RQ3 (PR #2300, merge 757df6ec).
- Warm-start the maximin active-set interior sub-solves from the previous round's weights and multipliers (`0.5·w0 + 0.5/m`): S1-M1, 1 thread, iterations D 66 → 40, A 157 → 26, I 45 → 68 (I regresses), wall D −19.4 %, A −45.5 %, I +6.2 %, all certified; P5, S RQ3 (PR #2283, merge 855ed338).
- Record `reports/s1-maximin-i-screen-margin/`: §323 I and §302 A safe screening remove 0 candidates on S1-M1/S1-M2 because the zero-multiplier (T·U·H)² term binds in 57 of 60 scenarios (max c/d ≈ 60–63); P3, S RQ3 (PR #2295, merge 49083147).
- Record `reports/s-rq1-leverage-cap/`: leverage-capped `logdet` (top 10 % leverage dropped) beats plain `logdet` in 8/8 cells (P2 HIT) but stays within 2 pp of `random` in only 1/8 (P1 MISS) on BANKING77, CLINC150, DBpedia-14 and LEDGAR; negative; S RQ1, P14 (PR #2301, merge c38197d0).
- Record `reports/s-rq1-prospective-3/`, a third prospective non-intent RQ1 dataset (LexGLUE LEDGAR, cc-by-4.0): `logdet` −9.94 pp (k = 500) and −8.22 pp (k = 2 000) vs `random`, P1 HIT, P2 HIT, P3 4/4 HIT; S RQ1, P14 (PR #2294, merge fdba0026).
- Record `reports/s-rq1-normalized/`: `logdet` on unit-norm features does not close the gap to `random` (P1 1/6 MISS, P2 5/6 MISS, P3 6/6 HIT) on BANKING77, CLINC150 and DBpedia-14; negative; S RQ1, P14 (PR #2292, merge 5c61a980).
- Compute the §321 lazy A step factor and `rho_hat` from one SVD per step: S1-A2 9.27 s vs 6.93 s uncertified (1.338×, P1 MISS), S1-A3 1.049× (P2 HIT); the largest scan part is the uncertified-shared residual (67.8 %); P5, S RQ3 (PR #2290, merge fb47992a).
- Record `reports/s1-cuda-a-outer-profile/` (Tesla T4, 0.06 CU): S1-M2 A outer loop 24.95 s; `solve_sub` 16.16 s (64.8 %), CPU-bound and equal on CUDA and CPU; `_maximin_ratio_certified_a` 4.84 s (19.4 %); 10/10 #2238 CUDA tests pass; P5, S RQ3 (PR #2274, merge c8f51a55).
- Add gate §321 certified SVD-residual bound on ‖X̂‖₂ for the §307 lazy A step factor: ε_ρ falls from 3.5e-8–0.84 to ≈ 1.2e-11 (Architect recompute: 20 pairs, cert/exact − 1 ≈ 1.2e-11); S1-A3 101.1 s vs 98.3 s uncertified (1.028×, 1 re-anchor vs 18 at base), S1-A2 11.74 s vs 9.65 s (1.217×, MISS, follow-up #2276); P3/P5, S RQ3 (PR #2265, merge fcc6b15e).
- Add gate §322 and certified maximin I ratio (`ratio_bound_certified` for I): S1-M1 I (K = 60, m = 100 001, B_k = I₂ + 0.5·e₁e₁ᵀ, 1 CPU thread) `ratio_bound` 0.999999783853, certified 0.999999783696, certificate 1.426 s of 24.09 s; P3, S RQ3 (PR #2264, merge a0bdd294).
- Fix: Frank–Wolfe normalises warm-start and returned weights so `weights must sum to 1` no longer appears after chained warm starts (found by #2253 GPU report); P3, 1.0 hardening (PR #2262, merge 40101124).
- Record `reports/p16-mass-certificate-betting/`, §318 vs §320 on the same seeds: D = 400 median G ratio betting/bernstein 0.489–0.496× in 4/4 cases; median draws 800 vs 1 600 at ε = 0.05 and 1 600 vs 6 400 at ε = 0.02 on C1/C5; P16 W95, S RQ2 (PR #2251, merge 674f4126).
- Record `reports/s1-cuda-a-cpu-locals/` (Tesla T4, 0.22 CU): CUDA A S1-M2 74.2 s vs 86.5 s base, locals 48.7 s vs 60.0 s, CPU A on the same VM 82.2 s; P5, S RQ3 (PR #2253, merge c232cdd3).
- Run maximin A local solves on CPU for CUDA inputs; P5 (PR #2247, merge 2403bd84).
- Record `reports/p16-mass-certificate/`, the §318 certificate on P16 C1–C3 and C5: at D = 400 median G is 0.135–0.173, ε = 0.05 certified 20/20 seeds on C1 and 5/5 on C5 at median 1 600 draws (C2/C3 doubling NOT_RUN); P16 W95, S RQ2 (PR #2249, merge 7228d881).
- Add gate §320 and `graph_mass_allocation(cs="betting")`, a variance-adaptive anytime-valid paired certificate: quadrature case (28 starts) G = 0.0626 vs 0.1256 (§318) at D = 400, ε = 0.01 certified at D = 3 200 vs 6 400; P16 W95 (PR #2246, merge 88576cbd).
- Add S5 literature and novelty audit for L03 (`papers/L03/`) (PR #2234, merge 59d8c152).
- Add gate §319 and the certified Cholesky-free I step factor for the §314 lazy scan: Gaussian I m = 10⁵, 1 thread 1.621 s vs 2.575 s non-lazy (1.59×), `inf` in 0/270 steps; P3/P5 (PR #2245, merge 6686853b).
- Add gate §318 and `graph_mass_allocation(alpha=, epsilon=)` with `regret_bound`, `envelope_size` and the §318 (d) doubling rule (`draws_used`, `certified`): quadrature case (28 starts) G = 0.1256 at D = 400 and 0.0043 at D = 6 400, ε = 0.01 certified at D = 6 400; P16 W95 (PR #2232, merge dfd9cff6).
- Add gate §317 and certified maximin A ratio (`ratio_bound_certified` for A): S1-M2 A 0.999999273764, certificate adds 5.6 s of 70.7 s on 1 CPU thread; P3, S RQ3 (PR #2231, merge 356141db).
- Fix: §314 lazy-I re-anchor after a non-certifying rescan (correctness only; no timing change); P3/P5 (PR #2230, merge 9a76587e).
- Record `reports/s1-cuda-a-profile/` (Tesla T4, 0.40 CU): CUDA A S1-M2 83.0 s, 60 A local solves 59.4 s (71.6 %) vs 44.4 s on 1-thread CPU, CUDA D 17.6 s; P5, S RQ3 (PR #2229, merge 0611b51a).
- Add S5 literature and novelty audits for L07, L11 and L14 (`papers/L07/`, `papers/L11/`, `papers/L14/`) (PR #2218, merge 3453002c; PR #2219, merge 8ee673f4; PR #2220, merge 7952cb7b).

- Add S5 policy: manuscripts developed in `papers/` of this public repository (Scientist decision #2198; PR #2215, merge a93c01a5).
- Add gate §316 and cubic-remainder D-box bound (`box_affine_bound(..., hessians_center=, hessian_lipschitz=)` for D), wired into `box_maximin_design` for D with any `whiten`: MM eps 0.1 boxes 39→36, certified; P9 (PR #2217, merge 9ea3696e).
- Add gate §314 and lazy I sensitivity scan in pairwise Frank–Wolfe: Gaussian I m = 10⁵, p = 10 skips 98.8 % of candidates, 4.4–5.35× faster, identical iterates; P3/P5 (PR #2214, merge efbdb8eb).
- Record `reports/p16-mc-mass/` C1–C3 (`--no-greedy`, D = 400, seeds 0–99): `mc_mass_two_stage` z vs `random` +1.98 / −0.23 / +1.42, z vs `rate_two_stage` +1.95 / +1.90 / +0.29, P4/P5 6/6 HIT; with C5 (#2190), **W26 G2 met**; P16 W95, W26 G2 (PR #2203, merge f2cbf10f).

- Record same-host Tesla T4 re-measure of S1-M2 after #2175 and #2187 (`reports/s1-certified-lazy-gpu/`): D `screen=True`/`screen=False` = 0.669× (CUDA) and 0.754× (CPU, 1 thread), all 8 rows certified; CUDA A still slower than 1-thread CPU A (82.7 s vs 55.1 s); P5, W26 G1 (PR #2204, merge 477172fa).
- Wire §313 cubic A-box bound into `box_maximin_design(..., hessians_center=, hessian_lipschitz=)`: Michaelis–Menten boxes 52→40, 116→50, 148→59 at eps 0.1, 0.01, 0.001, all certified; P9 (PR #2201, merge b76f042b).
- Add gate §315 and `ratio_bound_certified` (D) in `maximin_design(method="interior")` for m > 2 000: assembly-error-aware certified ratio, S1-M2 0.999999167496 ≥ 1 − 1e-6 (5.4 s certificate cost); P3, 1.0 hardening (PR #2200, merge 58008a85).
- Add gate §307 proved float64 margins (ε_a, ε_ρ, η_t) for the §304 lazy A scan, replacing the ad-hoc 1e-9: recorded cost S1-A2 7.6 s vs 5.3 s, S1-A3 67.6 s vs 50.3 s (loose ‖X‖₂ bound); P3/P5 (PR #2199, merge 5291bf80).
- Add `graph_mass_allocation`, the MC expected-posterior-mass two-stage policy (§309 (b)): matches report #2171 on P16-C5 seeds 0–9 (10/10); P16, W26 G2 (PR #2190, merge f594efea).
- Add gate §313 cubic-remainder A-box bound (`box_a_bound(..., hessians0=, hessian_lipschitz=)`, key `l_a_cubic`): Michaelis–Menten k = 8 bound −0.000162387, ≈ 39× tighter than §289; P9 (PR #2189, merge fee85a2c).
- Add gate §312 and nonnegative MC rate with delta-method SE in `graph_rate_allocation` (keyword `z`, keys `unresolved`, `se`): P16-C5 at 20 000 draws no longer raises (2 of 7 alternatives unresolved); P16, 1.0 bug (PR #2188, merge b05431c3).
- Add gates §310/§311 and certified lazy maximin skip test: float64 kernel envelopes (`cholesky_inverse`) and certified step factors ρ̄ replace the ad-hoc `1e-9` margin; S1-M2 D `screen=True`/`screen=False` = 0.719×, certified, with unchanged `lazy_evaluated` counts; Architect recompute 800/800 envelope rows and 80/80 ρ̄ against mpmath; P3/P5, W26 G1 (PR #2187, merge 31775e4f).
- Keep `_maximin_locals` warm start on CPU only (cold on CUDA) per #2174 (PR #2175, merge 74ebb0c3).
- Record GPU T4 same-host diagnosis of warm-started `_maximin_locals` on S1-M2: CUDA A locals 1.759× slower (three scenarios explode to 754–1 554 iterations on the `ai_updates` path), CUDA D 1.636×, CPU A 0.575× faster; 0.29 CU (PR #2174, merge 84a6048a).
- Update homepages (8 files) with December progress (PR #2173, merge e80153aa).
- Record MC expected-posterior-mass allocation on tanh P16-C5: `mc_mass_two_stage` z = +2.08 vs `rate_two_stage`, +0.63 vs `random`; fresh-CRN gain +0.0122 ± 0.0010 (PR #2171, merge 4a44806e).
- Fix: renormalise `away` weights on drift (`|Σw − 1| > 16 eps`), returned weights always pass `weighted_information` (PR #2169, merge 86fb7f4c).
- Add gate §304 and certified lazy A sensitivity scan in pairwise Frank–Wolfe: S1-A2 identical 2 305 iterations and `efficiency_bound`, 8.63× (AMD) / 6.77× (Intel, Architect recompute) less CPU time; S1-A3 (m = 10⁶) certified in 49.1 s where `main` capped at 300 s (PR #2168, merge 54269a54).
- Add gate §308 and record S1 deletion feasibility: deletion NO on all four S1 rows (recorded negative) (PR #2161, merge 384feefb).
- Record CUDA T4 warm-started `_maximin_locals` slowdown: slower on CUDA (S1-M2 A 88.50 → 135.05 s, D 19.48 → 28.85 s, certified; negative, diagnosis queued) (PR #2162, merge 68b732d7).
- Add gate §309 and record joint-BC falsification and C5 pilot: bound holds 120/120 but vacuous on C5 (Ĵ ≈ 2.03 vs error ≈ 0.49); `joint_bc_two_stage` `z = +0.30` vs `rate_two_stage` (negative for W26 G2) (PR #2160, merge af95cdec).
- Warm-start `_maximin_locals` with `w_prev`: CPU S1-M2 A −23.1 % (110.15 → 84.73 s), all certified (PR #2159, merge 77dee921).
- Add gate §306 and lazy certificate scan in `maximin_design(..., screen=True)`: **W26 G1 met** (S1-M2 D CPU 24.845 s vs 37.850 s = 0.656×, identical `ratio_bound`, certified) (PR #2152, merge 291f4632).
- Record GPU T4 §306 lazy certificate scan: S1-M2 D 1.362×, A 1.069×, 0.62 CU (PR #2153, merge c6e5d536).
- Record K = 3 §305 `global_ratio` vs §296 regret map: P1/P2/P4 HIT, P3 MISS (median `global_ratio/r̂` 0.311 at p = 1e-4) (PR #2151, merge 4151a538).
- Add gate §303 and maximin weight bounds / deletion `gamma` (PR #2141, merge 08bb1498).
- Add gate §305 and `global_upper`/`global_ratio` in `torchoed.causal.graph_information_bounds` (PR #2140, merge af2b56cc).
- Verify CUDA tests for #2114 and #2116 on Tesla T4: 16/16 PASS (`|Δ ratio_bound|` 1.33e-8; S1 A screening 0 screened) (PR #2142, merge 0fbffd86).
- Record S1 maximin restricted intermediate scans: P1 MISS (1.150×, negative) (PR #2139, merge e6eecdce).
- Add gate §302 and `maximin_design(criterion="A", screen=True)` safe screening (0 screened at K = 60) (PR #2138, merge fd5d5d2d).
- Record §300 posterior-robust two-stage vs MAP plug-in: P1 MISS (`z = +0.63` vs `rate_two_stage` on C5), P2 HIT, P3 MISS (PR #2130, merge 691617a7).
- Add Phase S RQ3 section and P16 measurements to `docs/TECH_REPORT.md` (PR #2129, merge 29f10ed).
- Record S1-A3 A-optimal designs at m = 10⁶: `away`/`multiplicative` with `screen_every=10` certify in 63.9 s / 65.1 s; `pairwise` spends 99.88 % of iteration time in the scan (PR #2121, merge 246c97f).
- Add gate §301 and sharp safe A screening in `screen_kiefer` (PR #2122, merge ef7f5f6).
- Relax CUDA tolerance to 1e-7 in maximin screening tests (PR #2119).
- Record K = 3 skewed-prior regret sweep: §296 certificates hold in every cell, min r̂ = 0.452 at p = 1e-4 (PR #2113, merge 7a3b587e).
- Record S1 CUDA baseline and float32 scan verdict: 1.23× CUDA D, 1.01× A; A dominated by local solves (PR #2112, merge e81c523a).
- Add gate §299 and `maximin_design(screen=True)` safe screening for D (0 screened at K = 60) (PR #2111, merge aa9c7aae).
- Add gates §298 and §300 and `torchoed.causal.graph_posterior_rate_allocation` (PR #2109, merge f76b103b).
- Add `maximin_design(scan="float32")` with §253/§276 interval screening of the certificate scan (PR #2098, merge c61233ac).
- Add frozen S1 solver cases (`benchmarks/s1/`, Linux x86-64 hashes, `--check`) and CPU baseline (PR #2097, merge 08cc2f5e).
- Record K = 2 nonuniform-prior regret sweep: §296/§297 certificates hold in every cell; P4 (min r ≥ 0.40) MISS, min r = 0.262 at p = 10⁻⁵ (PR #2096, merge 88af0292).
- Compare `approximate_design` methods on maximin A locals at m = 10⁶: only `pairwise` certifies; no faster method (PR #2095, merge d0ffe5b9).
- Run `maximin_design` active-set sub-solves on the CPU for CUDA inputs (PR #2094, merge 33aa9778).
- Record surrogate two-stage vs rate two-stage report (100 seeds): beats `rate_two_stage` by ≥ 2 SE on C1 and C2, no loss on C1–C3 (PR #2082, merge fabd9880).
- Record active-set maximin time split at m = 1 000 001 on a T4: D sub-solves 60 % of CUDA wall (2.72× slower than 1 CPU thread), A locals 56.8 % (PR #2081, merge b9dceaf3).
- Add gates §296–§297: `graph_information_bounds` keys `upper_bhattacharyya`, `ratio_certificate`, `guarantee`, and `graph_pair_allocation` keys `global_upper_bound`, `global_gap` (PR #2080, merge 02b2e600).
- Wire §289 tangent dual into `box_maximin_design` A with `whiten=True` (PR #2079).
- Add `graph_pair_allocation(method="mirror")` (§295, PR #2071, merge db050468).
- Add `graph_pair_information` and `graph_pair_allocation` (§294, PR #2064).
- Add `wasserstein_robust_design(method="interior")` (§291, PR #2061).
- Run `maximin_design`, `maximin_certificate`, and `box_maximin_design` at `m > 10⁶` candidates by sizing the internal element budget to the caller's `F` (PR #2069).
- Add `kl_robust_design(method="interior")` (§291, PR #2054).
- Polish D/A local optima short of `1 − local_tol` in `maximin_design` via a support-restricted interior solve, certified on all candidates (PR #2063).
- Add P9 gate §289 and `box_a_bound(tangent_dual=True)` for O(R²) tangent-dual A-box bounds (PR #2044).
- Add P9 gate §285, `box_a_bound(second_order=True, hessian_metric=...)`, and allow `box_maximin_design(criterion="A", whiten=True)` (PR #2042).
- Pin `torch==2.15.0` in the `ax` and `botorch` CI jobs (PR #2041).
- Record Phase S RQ1 diagnostics on BANKING77 and CLINC150: logdet trails random by 13–33 pp; coverage explains the gap only at `k = 500`, label-distribution shift persists at `k = 2000` (PR #2024, merge a6169580).
- Diagnose the `_maximin_interior` stall on logistic cells: the certified ratio is capped by the local `efficiency_bound`s, which `pairwise` leaves short of `1 − 1e-6` at `max_iter = 100 000` (CPU dependent) (PR #2023, merge eaba9202).
- Commit the Phase S ROADMAP, VISION and AGENTS text and the public `docs/PAPER_PIPELINE.md` (PR #2021, merge 7df60b4e).
- Run W25 frozen held-out H69–H70 once as-is: 2/2 MATCH (PR #2019, merge fe1fd94c).
- Benchmark `graph_posterior` on P16-C1..C3 and nonlinear C5 (100 seeds): `balanced` beats `observational` by ≥ 2 SE on C2 and C5, no significant difference on C1 and C3 (PR #2022, merge 7f25df57).
- Add P16 gate §284 and `graph_posterior` with unknown edge weights (linear and tanh) (PR #2018, merge 3d9df213).
- Compare active-set vs full interior-point maximin search on 7 stalled logistic cells: both certify 1/7 and `(2, 100, 1)` stalls at `|S| = 4` (inner-solver stall, negative) (PR #2007, merge 4c9fb316).
- Add ten robust D-maximin OEDBench catalogue entries certified over continuous parameter boxes (`10/10` certified; MM/Exp in §281 log mode) (PR #1995, merge d3006f3b).
- Switch `kiefer_design` default `method` from `"multiplicative"` to `"away"` (#1975: 14/14 vs 9/14 frozen calls reach tol; pass `method="multiplicative"` for the old behaviour) (PR #2005, merge b4144573).
- Add §283 deterministic Gaussian EVSI for `J >= 3` actions at rank `<= 2` (PR #1996, merge 43784049).
- Benchmark `bayes_risk_allocation` vs `random`, `effect` and `observational` on P16-C1..C3 (`200` paired replicates): `bayes_risk` does not beat `random` by 2 SE in squared error on any case despite lower Bayes risk (PR #1986, merge 7e9a231f).
- Measure §282 certified optimality gaps of causal-effect allocations on P16-C1..C3: best certified relative gaps `17–28 %` (`B/R ≈ 0.72–0.83`) (PR #1998, merge 6abc1620).
- Add P16 gate §282 Bayes-risk lower bound (`effect_risk_moments`, `effect_risk_lower_bound`, `risk_lower_bound_allocation`) (PR #1997, merge d8ff0035).
- Measure float32 cast-once D/A search on CUDA T4 (`tol = 1e-6`): removes #1942 multiplicative-D slowdown (`1.000×` at `10⁵`, `1.14×` faster at `10⁶`), while float64 `away` remains fastest (`D 11.23 s`, `A 51.53 s` at `10⁶`; `0.82 CU`) (PR #1993, merge cb1db8f7).
- Record W25 evidence batch 12 capability matrix updates and `p9-box-log` interval fix (PR #1994, merge 6d87337c).
- Add P16 gate §280 `effect_bayes_risk` (Rao-Blackwellised MC Bayes risk) and greedy `bayes_risk_allocation` (PR #1979, merge 6860099a).
- Add active-set wrapper around `maximin_design(..., method="interior")` for `m > 2 000` with §161–§162 certificates on all candidates (`m = 100 001` and `K = 200, m = 4 000` certified) (PR #1978, merge 1079256c).

## [0.11.0] — 2026-12-16

Pre-release rehearsal consolidating phases P5–P17 since 0.10.0 (56 → 146 root exports in `torchoed.__all__`, +90 added, zero removals, torch-only core):

- **Core solvers & GPU scale (P3, P5, P11):** interior-point maximin for D/A/I, float32 cast-once search, CUDA T4 A-optimal `m = 10⁶` (`81.6 s`), right-side leverage solve, Kiefer Φ_q and E-optimal certified first-order solvers, candidate screening.
- **Continuous & robust OED (P9, I1):** grid-free Bernstein certificates on cubes/balls/simplices, `box_maximin_design` with metric-whitened bounds (6/6 published MM/Exp cases certified), KL/Wasserstein/regret robust designs, 162-problem OEDBench certified catalogue.
- **Bayesian, decision & selection (P12–P15):** differentiable D/A/I/entropic design layers, certified EVSI and robust EVSI (TV/KL/Wasserstein), training-data selection & DPP batching, compound D/A/E Pareto fronts with rounding loss and Studio `/api/pareto`.
- **Causal & quantum OED (P16, P17):** linear-Gaussian SCM intervention/graph/effect allocation, unknown-variance NIG posteriors, hidden confounding, calibrated 3-stage causal effect workflow, quantum state/noise-robust measurement design.
- **API & docs (P4):** modular package layout, 146 frozen signatures and return keys, provisional submodule policy, user guides for P9/P13/P14/P16/P17, held-out verification (W24 H66–H68: 2/3 MATCH).

- Fix deep-tail F/t p-values with the direct incomplete-beta tail and shared continued fraction (§154).
- Speed up F/t p-values by evaluating only the continued-fraction branch each entry uses (#719).
- `approximate_design` solves for the leverages with a right-side triangular solve, removing the CUDA slowdown above about 4·10⁵ candidates (#709).
- Cache float64 CUDA A/I sensitivity updates in `approximate_design` (§157, #821).
- `box_certificate` and `continuous_design` report A/I `value` with the `approximate_design` sign, −tr(B M⁻¹); certificates and committed reports are unchanged (#1049).

### Added

- Compare Kiefer Φ_q methods on 7 frozen non-held-out pairs × 2 tolerances: `method="away"` reaches tol in `14/14` calls (median `3.46 s`) vs `multiplicative` `9/14` (median `3.69 s`) (PR #1985, merge e1cb0a01).
- Benchmark `maximin_design(..., method="interior")` on #944 applications (`4/4` certified vs `0/4` old default) and logistic scaling (`6/18` vs `1/18`) (PR #1984, merge 22a65f26).
- Record W24 G3 docs batch 11 capability matrix updates (PR #1983, merge 20845a32).
- Update technical report through Week 24 (PR #1982, merge 4f98630e).
- Commit Week 25 goal (`docs/WEEK_GOAL.md`) (PR #1981, merge 80fb516f).
- Add integer run counts with rounding loss and `run_delta` to Studio `/api/pareto` (ChemReact `λ = 0.5`, `12` runs: D-efficiency `0.9560`) (PR #1970, merge d853bac3).
- Add P9 gate §281 log-parameter box bounds: six published continuum rows `6/6` MATCH in log parameters; Exp `[1, 20]` at `eps = 0.001` certified `[0.690634, 0.691226]` in `78` boxes (PR #1977, merge 861494f2).
- Run W24 frozen held-out H66–H68 once as-is: 2/3 MATCH, H67 NO_MATCH at `max_iter` (PR #1972, merge f5eb23ea).
- Cast `F` once in float32 search and run multiplicative D in float32 with §253 sensitivities: CPU `m = 10⁵` D `1.05×` vs float64, A ≈ parity (PR #1968, merge bd155436).
- Add P16 end-to-end three-stage causal effect workflow: `1 000` replicates, `|z| ≤ 2.18` on all `12` case-policy pairs, coverage `0.937–0.960` (PR #1967, merge 2d2fe358).
- Record CUDA T4 A-optimal benchmark at `m = 10⁶`: away `81.6 s` at `tol = 1e-9` (`504.0 MiB` peak); `m = 10⁵` away CUDA `4.72×` CPU; float32 Gram A `1.001×`; multiplicative/mirror/PDHG `> 600 s` at `10⁶` (PR #1965, merge bdde8171).
- Fix P13 TV LP best-bracket tracking in `robust_evsi`: all `30` TV rows reach tol in `≤ 27` iterations (`2 033 → 23/22`), every bracket inside the previous one (PR #1955, merge a9f2df30).

- Add gate §279 and `nig_node_posterior` for causal effect posteriors with unknown noise variances (PR #1966, merge 8bc8c524).
- Add gate §278 and one-sided D-optimal derivative at degenerate optima via primal active-set QP (PR #1957, merge 6228eff8).
- Add interior-point search for A/I maximin and fast local box optima via shared `_maximin_interior` (PR #1948, merge 4b71d3bd).
- Compare Bhattacharyya surrogate vs exact discrete graph information: mean exact `I(d_L*)/I*` `0.9973–0.9993` over `500` instances while `L/I` is `0.50–0.70`; the surrogate certificate certifies the surrogate only (PR #1956, merge 4bd0ac02).
- Add gate §277 and `torchoed.causal_confounding` for hidden confounding with known error covariance (PR #1954, merge 7872e3b2).
- Record W24 G3 docs batch 9 changelog and capability matrix updates (PR #1953, merge 5b5237a9).
- Run P16 certified integer allocations under intervention costs over `200` seeds: every certified policy beats random in effect squared error (`z` `−4.9` to `−7.8`); `graph` wins identical-graph mass on `C3` (`z` `3.1`), no `2`-SE win on `C1`/`C2` (PR #1952, merge e7126aa6).
- Record P17 measurement design under realistic noise: worst-case gains over uniform `0.32 %–3.15 %`, average gain up to `6.78 %`, nominal design worse than uniform in the worst case at every tilt level; `N = 3 000` shot simulation agrees with exact `N·MSE` (PR #1951, merge ca4353c3).
- Add §272 `robust_effect_allocation` and `effect_posterior` for causal total-effect OED (PR #1950, merge cddecc76).
- Add §274 finite-shot Bayes-risk interval and allocation: gain of the optimum over uniform `0.0006 %` / `0.030 %` / `0.047 %` at `N = 30` / `300` / `3 000` (PR #1949, merge 6bf7306c).
- Add user guides for robust design (P9), causal OED (P16), and quantum OED (P17) (PR #1932, merge 71d877d7).
- Add §275 degenerate D-optimal layers; certificate no longer rounds a positive gap to zero (PR #1928, merge 331b6764).
- Record P11/P5 CUDA T4 profile for remaining paths: `subset` `6.5×` and `sensor` `5.0×` faster on CUDA; float32 D slower than float64 (`0.617–0.940×`); A at `m = 10⁶` away `25.9 s`, multiplicative `114.1 s`, mirror/PDHG `>150 s`; maximin interior search exceeds its element budget at `m = 4 000` on CPU and CUDA; `torch.compile` PDHG `NOT_COMPARABLE` (PR #1942, merge 6b068382).
- Share the interior-point maximin search for worst-case quantum allocation: `20/20` instances converge in at most `7` iterations vs `6/20` before (PR #1926, merge 32722717).
- Add Studio trade-off front `/api/pareto`, also exposed in the MCP tool and the R bridge (PR #1894, merge 65a24cdf).
- Add gate §276 and float32 multiplicative search for the A criterion: parity on the CPU (PR #1931, merge 44bab139).
- Refresh all `60` robust EVSI rows in the P13 example (`152 s → 14 s`); the best net experiment changes for `P13-C3` in three of four ambiguity sets (PR #1930, merge 784458e7).
- Run frozen held-out `P16-C4` once as-is: `graph` and `random` separate the class (mass `1.000`), `observational`/`parameter`/`effect` do not (`0.750`); `effect` `0.0540 ± 0.0648` vs `random` `0.0412 ± 0.0447` in squared error (PR #1929, merge 292c2ba9).
- Add gates §272/§273 and `torchoed.causal_budget`: intervention costs, integer counts with a certified rounding loss, and exact discrete graph information (PR #1927, merge 0664ee53).
- Add user guides for decision-focused design (P13) and training-data selection (P14) (PR #1909, merge 3274e04f).
- Add `box_maximin_design(master="interior")`: all `6/6` published cases certified over the whole parameter interval (`78` to `2 841` boxes, `25` to `208 s`), and fix weight-drift failure in `maximin_design(method="interior")` introduced in #1890 and never released (PR #1906, merge 95bb0908).
- Add KL-ball interior-point search for `robust_evsi`: median bracket width `7e-10` on `300` instances (PR #1910, merge 33a18a8b).
- Run `P16-C1..C3` at matched budget with five seeds: `graph` separates graphs on `C3` (mass `0.997` vs observational `0.499`); `effect` does not beat `random` in squared effect error on `C1` and `C3` (PR #1907, merge 7e9889c6).
- Update `docs/TECH_REPORT.md` with P11–P17 sections and P5/P7 updates (PR #1908, merge a68abaf4).
- Rerun published maximin cases with `method="interior"`: `6/6` MATCH in `3.5–6.5 s` vs `249–295 s` (`2/6` before) (PR #1905, merge cdece294).
- Add §271 `round_compound_design` and `integer_front_bound` for multi-objective run-count rounding (PR #1904, merge 90d1eeb7).
- Add TV-ball linear-program solver for `robust_evsi`: bracket width `≤ 4.7e-9` on `300` random instances, `Y = 14 641` in about `1 s` (PR #1891, merge c49bdca4).
- Record causal OED entry reuse assessment and exact discrete smoke (PR #1888, merge 50edca22).
- Run `test` and `min-torch` CI jobs in parallel with `pytest-xdist`: median job time `−33 %`, up to `−70 %` on Windows (PR #1887, merge 64465932).
- Add multi-objective design user guide (PR #1892, merge f77356fb).
- Add continuous pricing EVSI example (§256): EVSI design gains `1.4 %` over EIG without cost and `59 %` of net value at `k = 0.1` (PR #1886, merge b325a710).
- Add `maximin_design(method="interior")`: published exponential-decay grid certified at `1 − 1e-9` in `13` iterations (PR #1890, merge 5e2ae350).
- Add §270 `apply_channel`, `confusion`, and `robust_measurement_allocation` for noisy/robust quantum design (PR #1880, merge ad6804f3).
- Add §268 `effect_allocation` for causal total-effect OED (PR #1866, merge e74ff38c).

- Add §267 `graph_allocation` for causal graph discovery in `torchoed.causal` (PR #1864, merge 121fbe56).
- Add §266 `compound_e_design` and certified adaptive D–E front (`δ = 9.665e-4`, 20 solves, PR #1847, merge 8ba44988).
- Add simulated qubit and two-qubit tomography evidence for P17 (two-stage beats uniform in 5 of 6 cells for `r_b`, no gain for `r_a`, PR #1867, merge a6c4300f).
- Add §269 `torchoed.quantum` for quantum Fisher information and measurement allocation (PR #1862, merge 3978341f).
- Record BANKING77 protocol-v2 V-optimal selection (§219): beats logdet and loses to random (`0.604` vs `0.726` at `k = 2 000`, recorded negative, PR #1865, merge 31a6063d).
- Add §265 `scm_parent_covariances` and `intervention_allocation` for causal SCM design (PR #1859, merge 93cf17cd) and freeze simulated causal OED cases P16-C1..C6 (PR #1844, merge b6556941).
- Add robust gross EVSI brackets to the P13 decision example (valid but loose; all rows stopped at `max_iter`, PR #1831, merge b1686a5f).
- Add batched lazy greedy in `select_subset_greedy` and W86 scaling to `m = 10⁶` (`24×` fewer evaluations than plain but slower: `17.1 s` vs `9.6 s`; sketch bounds void for `r < rank`, PR #1860, merge befc9303).
- Record P7 DAD location-finding run 3: `sPCE 10.839 ± 0.040` vs published `10.926 ± 0.036` (**MATCH** under the 2-sigma rule; one training seed; `sNMC 11.586` below published `12.382`; P7 exit criterion met, PR #1861, merge 69939bf0).
- Add §256 `gaussian_evsi` for Gaussian-linear decision-focused OED (PR #1858, merge 9146f734).
- Add CI `oracles` job running scipy oracle tests and raise `min-torch`/test timeouts (PR #1863, merge 2d5b8b6d).
- Record BANKING77 protocol-v2 unsupervised cluster-quota logdet selection: `0.666` vs random `0.726` at `k = 2 000` (recorded negative, PR #1848, merge 59cede7f).
- Add §264 `robust_compound_design` and robust maximin D–A front (`δ = 7.7e-3 ≤ 1e-2`, PR #1835, merge 17f71802).
- Add §255 `entropic_linear_layer` for differentiable A/I design (PR #1827, merge bbcd6d4b).
- Add §261 `worst_case_risk` and `robust_evsi` for TV/KL distributionally robust EVSI (PR #1815, merge c1570d19).
- Add industrial 3² RSM D–I front (`δ = 8.43e-4`) and exhaustive `n = 8` integer enumeration (2 non-dominated values, 8 designs, PR #1828, merge de591eee).
- Record P17 W97 entry reuse assessment and Pauli POVM Fisher smoke (PR #1846, merge 87068948).
- Record PDHG CUDA D PASS at `m = 10⁶` on Tesla T4 (bound `0.99999949`, 90 iterations, `2 008 s`); A NOT_RUN (PR #1845, merge b367e96f).
- Add §263 `select_subset_greedy` lazy/stochastic greedy with certificates (lazy `4 872` vs plain `39 810` evaluations on `2000 × 8`, PR #1833, merge 89d51e9e).
- Record P14 token-budget selection under protocol v2: random under budget beats both logdet selectors at k-budgets 500 and 2000 (recorded negative for logdet, PR #1832, merge 1770a2b4).
- Add §262 `cost_front_bound`, adaptive D–A front (`δ = 9.86e-4 ≤ 1e-3`) and cost front gap `8.44e-3` (P15 W91 exit criterion met, PR #1830, merge 18709aa2).
- Add P13 decision-focused OED example on frozen P13 cases comparing random, max-EIG, and max-net-EVSI (§254, PR #1799, merge ea9b42e2).
- Add float32 away-step Frank–Wolfe search with §253 sensitivities and float64 finish; CPU result negative at m = 10⁵ (0.726×, PR #1801, merge 4e4c44d9).
- Add §252 restricted-Newton A/I finish in `approximate_design` (400 × 6 A instance certified 1 − 7e-16 in 0.11 s, PR #1800, merge f7683879).
- Add reproducible D–A Pareto fronts and integer dominance oracle example for P15 (PR #1812, merge 0a5a88eb).
- Record W87 BANKING77 / SmolLM2-135M protocol-v2 linear-probe benchmark (full pool 0.8263, random k = 2000 0.7258, zero-shot 0.0130, PR #1816, merge 9c5e12a2).
- Add `front_bound` and `cost_constrained_d_design` for certified multi-objective fronts (§260, PR #1814, merge 5fc05a30).
- Add `select_subset_groups` for group-quota subset selection (§259, PR #1813, merge ba2bacac).
- Add exact finite-case `evsi` with Bayesian optimal decision value (§254, PR #1793, merge fc323bcf).
- Add matrix-free CG adjoint option for `entropic_d_layer`; CG backward measured 10–26× slower than Woodbury at p ≤ 30 (recorded negative, §251, PR #1798, merge 5f5a5433).
- Add `select_subset_budget` for budget-constrained subset selection (§258, PR #1797, merge b39afa27).
- Add `compound_design` and `epsilon_constraint_design` for D/A/I multi-objective fronts (§257, PR #1796, merge 2b9d7b6b).
- Record W87 BANKING77 / SmolLM2-135M protocol-v1 selection benchmark as uninformative (chance level) with protocol v2 pending (PR #1795, merge 9b63388d).
- Record P15 multi-objective OED entry reuse assessment and exact D–A Pareto front smoke (PR #1794, merge b691ac1b).
- Finish float32 Gram multiplicative D search with a float64 certificate (§246); no speed-up at m = 10⁵ (0.81×, recorded negative, PR #1779, merge 7c096ab9).
- Add certified A/I differentiable design layer `linear_optimal_layer` (§252, PR #1776, merge e1a25175).
- Freeze W87 P14 data-selection benchmark (PR #1780, merge bfd5bf64) and record P14 entry reuse assessment against an exact logdet oracle (PR #1778, merge c3a9c8e5).
- Certify float32 sensitivities with a-priori intervals (§253, PR #1777, merge e89f2d75).
- Evaluate PDHG certificates without batched broadcasting on CPU (PR #1773, merge 741fce05; CUDA confirmation #1765 pending).
- Add the §249 entropic D-optimal design layer (PR #1741, merge 6fe695e1).
- Certify float32 sensitivities with §250 residual intervals (PR #1754, merge 41022b9a).
- Benchmark all sixteen frozen CPU operator cases (PR #1753, merge 2bd5938a).
- Compare unrolled and implicit differentiation on four problem sizes (PR #1744, merge a2c06e51).
- Record P13 reuse with exact EVSI 6/25 on the toy problem (PR #1756, merge 3fd09827).
- Diagnose a CUDA PDHG false efficiency certificate in the batched primal calculation (PR #1755, merge c8246552).
- Record twelve same-host timing pairs and eleven hotspot rows from the partial L4 profile (PR #1743, merge 67291297).
- Demonstrate continuous relaxation and replicated rounding alongside distinct-candidate exact designs (PR #1742, merge e6e74f6c).
- Record the frozen inputs and P5/P12 evidence in the fourth W24 docs batch (PR #1752, merge 9b9d5c1c).
- Refine singular c-optimal input spectra by §247 Elfving column generation (PR #1732, merge 64f022fd).
- Freeze sixteen P11 operator inputs. The raw-draw SHA-256 hashes reproduced on three Linux x86-64 hosts (PR #1716, merge 95129953).
- Record the P5 million-candidate CPU mirror gap rows at p = 10. The D and A rows reached the nine-minute cap on an eight-core Ryzen 7 4800H and are marked NOT_RUN (PR #1733, merge c484f782).
- Add the P12 W79 learning example through d_optimal_layer. Autograd matched central differences to 8.56e-11 relative error and all 40 descent steps were certified (PR #1734, merge 0d780b8a).
- Extract shared Gram and Cholesky log-determinant operators and consolidate simplex projection and scenario statistics for W73 (PR #1710, merge 62c14661).
- Record the P11 accelerator reuse assessment on Windows, with Linux smoke assigned to #1705 (PR #1711, merge d1670bf2).
- Record P9 exit evidence: exported Michaelis–Menten and exponential-decay certificates certify all six continuum references (PR #1717, merge b2747a89).
- Record the P12 entry reuse assessment (PR #1719, merge fb82fe1d).
- Profile 17/20 W74 CPU rows; away-step spent 70–92% of self CPU time in the other family (PR #1715, merge 6eb0deea).
- Add §246 float32 Gram and certification evidence: certified D loss 4.46e-4 for one million candidates with chunk size 4096 (PR #1718, merge ff0efc6c).
- Add the §248 composable D-optimal design layer, d_optimal_layer (PR #1731, merge 9a33efff).

- Enable safe D/A candidate screening for Burg mirror descent in `approximate_design` (§237, #1647).
- Add `approximate_design(method="pdhg")`: Chambolle–Pock PDHG for D/A with primal and dual efficiency certificates (§240, #1657).
- `regret_robust_design` uses the §232 adaptive mirror-prox step with an averaged-cut lower bound and returns `step_sum`, `halvings` and `rate_bound` (§232, #1631).
- Add `evaluation_subset` and `evaluation_estimate`: conditional Poisson evaluation-set sampling, the difference estimator, and a design-unbiased Sen–Yates–Grundy variance estimate with its standard error (§238, #1648).
- Add the §242 second-order output-error input-spectrum reproduction, `reports/p8-input-oe2/` (#1673).
- `spce_policy_design(optimizer=)` carries Adam state across training stages (PR #1663).
- Declare the `torchoed[bayes]`, `torchoed[inverse]`, and `torchoed[platform]` extras without additional dependencies and verify them in the wheel job (PR #1672).
- `approximate_design(method="pdhg")` uses the Malitsky–Pock linesearch with step-weighted averaging and certificates at the iterate and the average (§241, #1666).
- `evaluation_subset(scale=)` allocates inclusion probabilities proportional to a predicted residual scale with a uniform mixing floor (§239, #1658).
- Add `mm_efficiency_certificate`: certified minimum Michaelis–Menten D-efficiency over a parameter interval by best-first curvature bounds (§234, #1643).
- Add `input_spectrum_refine`: continuum D-efficiency certificate and Newton/Frank–Wolfe refinement of output-error input spectra (§244, #1685).
- Move pairwise and away-step Frank–Wolfe search to `solvers/frank_wolfe.py` as modular slice M3i (PR #1690).
- Add `expdecay_efficiency_certificate` for one-parameter exponential-decay D-efficiency in b and log b, certifying all three §235 references (§236, PR #1691).
- Record P5 screening and mirror GPU evidence: 22/26 measurements on L4 and T4; four NOT_RUN after three Colab assignment losses (PR #1653).
- Inventory 262 entries across six shared operator families for P11 (PR #1692).
- Extend `input_spectrum_refine` to continuum L/c certificates and refinement (§245, PR #1699).
- Add the adaptive A-mirror trial rule and cap doubling at the proved threshold (§243, PR #1700).

- Add `approximate_design` for approximate D-, A- and I-optimal weights on a candidate set, CPU or CUDA float64, with an equivalence-theorem efficiency bound (`docs/P3_GATE.md` §149–§152).
- Add `efficient_rounding`: Pukelsheim–Rieder rounding of weights to n runs, returning counts, repeated candidate IDs and the efficiency bound ε (§151).
- Add `examples/approximate_rounding.py`, a runnable approximate D-optimal design rounded to 9 runs, tested in CI (#721).
- Add cubic D-optimal closed-form test with exact Fraction certificate (#756).
- Add efficient-rounding epsilon comparison tests against frozen R references (#691).
- Add optional `initial_weights` to `approximate_design` for related D/A/I solves, preserving the caller's weights and computing a fresh efficiency certificate (#777).
- Compose replicated D rounding and exchange polishing in `round_and_polish` (§155, #745).
- Add `distinct_d_efficiency_bound`, a post-hoc top-n leverage bound on the D-efficiency of distinct-ID exact designs (§156, #794).
- `approximate_design` accepts a three-dimensional `F` of shape (scenarios, candidates, parameters) and returns one shared weight vector for the mean D, A or I criterion over finite prior scenarios, with a finite-scenario certificate and `prior_batch_size` scenario batching (§158–§159, #837).
- Add `maximin_certificate`, the §161 (D) and §162 (A/I) standardized maximin certificates of a common design over finite scenarios (#866).
- Add single-scenario closed-form oracle tests for `maximin_certificate` (#889).
- Add `torchoed.blocks` with `block_design_diagnostics` (incidence, concurrence, information matrix, canonical efficiency factors, A/D/E efficiencies, BIBD check) and `cyclic_block_design` (#936).
- Add `torchoed.crossover` with `williams_design` and `carryover_counts` (#938).
- Add `intrablock_analysis`: block-adjusted treatment effects and intrablock ANOVA for incomplete block designs (#939).
- Add the runnable `examples/maximin_certificate.py`, tested in CI (#876).
- Add `maximin_design`, a common-weight standardized maximin D/A/I optimizer over finite scenarios (smoothed Frank–Wolfe, §163), returning the §161/§162 certificate (#884).
- Add away steps to `maximin_design` (§164, #966).
- Add the runnable `examples/maximin_design.py`, tested in CI (#918).
- Add `block_design`, reusing blocked `optimal_design` (#937).
- Add the wrap-around L2 discrepancy `wd2` to `space_filling_diagnostics` (#940).
- Add a test that every public name has a docstring (#917).
- Add `box_certificate`, the Bernstein sensitivity bound that certifies full quadratic D/A/I approximate designs on [−1, 1]^k without a candidate grid (§166, #1001).
- Add `mnl_information` and `choice_error`: multinomial-logit choice-design information and local or Bayesian D-, DB- and A-errors (§167, #1011).
- Add the runnable `examples/box_certificate.py`, `examples/block_designs.py` and `examples/crossover_williams.py`, tested in CI (#1010, #955, #956).
- Add agricolae 1.3-8 `design.bib` reference tests (#954).
- Freeze the public API signatures in a test and add `docs/API_POLICY.md` (#997).
- Add the OEDBench seed: a frozen JSON suite of quadratic cube problems with a TorchOED runner (#1009).
- Add the separate `torchoed-mcp` package: a stateless MCP server whose `generate`, `evaluate`, `compare`, `fit` and `profile` tools call only the public API (#1022).
- Add `continuous_design`: a grid-free vertex-direction optimizer for full quadratic D/A/I designs on [−1, 1]^k with Bernstein point selection and a fresh whole-cube efficiency bound at every stop (§168, #1016).
- Add `choice_design`: a multi-start single-row exchange optimizer for local or Bayesian D-/A-error MNL choice designs (§167, #1023).
- Add the OEDBench grid-free column: `continuous_design` on the k ≤ 4 quadratic cube problems, 12/12 certified with gains within ±1e-9 of the 3-level grid optima (#1045).
- Add the R package `r/torchoed`: thin `reticulate` wrappers over the `torchoed-mcp` tools returning data frames, checked by a strict `R CMD check` CI job (#1037).
- Add `information_batch`: GP information-gain batches from a latent covariance by fixed-ridge D-exchange, the BoTorch/Ax adapter boundary with no new dependency (§169, #1036).
- Add the runnable `examples/choice_design.py` and `examples/information_batch.py`, tested in CI (#1046, #1059).
- Add `alpha_design`: resolvable α-designs from generating arrays with exact DFT efficiency factors, the universal A-efficiency bound and a normalized single-entry exchange search (§170, #1051), with the runnable `examples/alpha_design.py` (#1065).
- `box_certificate` and `continuous_design` compute the Bernstein enclosure in output tiles, so `max_elements` bounds memory per tile; the OEDBench grid-free column certifies all 15 problems including k = 5 (#1058).
- Add the certified OEDBench catalogue v0: 18 full-quadratic cube D/A/I designs for k ≤ 6 with efficiency lower bounds ≥ 0.999999998, the k ≤ 5 rows reused from the committed grid-free run and k = 6 newly certified (`reports/i1-catalogue/`, #1067), and its generated website page `oedbench.md` (#1071).
- Add OEDBench catalogue v1: 99 finite-candidate D/A/I problems (3-level cube grids for k = 2–8 with linear, interaction and quadratic models; {q, 4} simplex lattices for q = 3–8 with Scheffé linear and quadratic models), each with an equivalence-theorem efficiency bound ≥ 0.999999 on its candidate set, for 117 catalogue problems in total (`reports/i1-catalogue-grid/`, #1123).
- Test `williams_design` against the frozen crossdes 1.1.2 `williams()` references: equal row for row for t = 2..9 (#1076).
- Freeze the return kinds and dict keys of all 74 public names in `tests/api_return_keys.json` (#1072) and record the third freeze in `docs/API_POLICY.md`.
- Add `maximin_rounding`: rounds common standardized maximin weights to n runs with the §165 finite-scenario certificate, the larger of the direct and the transferred bound (#1081), with a runnable example (#1087).
- Add the OEDBench R runner: OptimalDesign 1.0.1 `od_REX` on the 15 seed problems through `r-oracle.yml`, re-scored by TorchOED, 15/15 MATCH (#1082, `reports/i1-oedbench-r/`).
- Add the OEDBench catalogue v1 R runner: OptimalDesign 1.0.1 `od_REX` on all 99 catalogue v1 problems through `r-oracle.yml`, re-scored by TorchOED: 0 certificate violations, 93 MATCH, 6 NO MATCH where `od_REX` stopped at its 6 s limit below the TorchOED value (#1133, `reports/i1-catalogue-grid-r/`).
- Add the `torchoed-mcp` `studio` tool, forwarding one Studio step to `torchoed_studio.server.handle`; the 14 published Studio steps (ChemReact, Oats) replay through it to 1e-10 (#1134).
- Add the R wrapper `toe_studio(endpoint, body)` in `r/torchoed`; the 14 published Studio steps replay through it under strict `R CMD check` (#1135).
- Add the OEDBench catalogue v1 AlgDesign runner: AlgDesign 1.2.1.2 `optFederov` (approximate) on all 99 catalogue v1 problems through `r-oracle.yml`, re-scored by TorchOED: 0 certificate violations, 52 MATCH, 47 NO MATCH (all 33 A problems, 7 D, 7 I) (#1141, `reports/i1-catalogue-grid-algdesign/`).
- Add the P7 entry reuse report: Pyro 1.9.2 `nmc_eig` runs on torch 2.15 (45/45 rows); its NMC mean exceeds the exact linear-Gaussian EIG by more than 3 MC SE in 7/9 groups, with the excess falling as M grows (#1140, `reports/p7-pyro-oed-reuse/`).
- Add `linear_gaussian_eig(X, prior_covariance, noise_sd=1.0)`: closed-form expected information gain of the linear-Gaussian model in nats, batched over designs, checked against the n×n Sylvester form (#1148).
- Add the external R runner table (OptimalDesign `od_REX`, AlgDesign `optFederov`) to the OEDBench results page, generated from the committed runner results (#1150).
- Add exact A/I CPU vs CUDA evidence on NVIDIA L4 (run 4): 5/5 completed pairs with equal ids up to m = 10⁵; CPU/CUDA 11.55× (A) and 12.22× (I) at m = 10⁴, 5.08× (A) at m = 10⁵; I on CPU at m = 10⁵ reached the 2 h pair limit (#991/#996, `reports/w23-exact-gpu-run4/`).
- Add exact A/I CPU vs CUDA evidence on Tesla T4 (run 5, partial): 4/4 completed pairs with equal ids at m = 10³ and 10⁴, CPU/CUDA 2.42×–32.90× on a 2-thread host; m = 10⁵ not reached before Colab ended the session (#1145, `reports/w23-exact-gpu-run5/`).
- Add `greedy_eig_design(F, prior_covariance, n, noise_sd=1.0)`: greedy sequential linear-Gaussian EIG selection with rank-one posterior covariance updates, checked against brute-force `linear_gaussian_eig` at every step (#1156).
- Add the OEDBench catalogue v1 `od_REX` time-limit check: with `t.max = 60` the 6 problems that were NO MATCH at `t.max = 6` all MATCH, 0 certificate violations, 152.5 s total R time (#1154, `reports/i1-catalogue-grid-r-tmax60/`).
- Add the website page `r_bridge.md` for the R package `r/torchoed`: install, the six wrappers and an example (#1155).
- Add the OEDBench ball-grid catalogue: 45 D/A/I approximate designs on 5-level grid points inside the unit ball (k = 2–6, linear / interaction / quadratic), 45/45 PASS with candidate-set efficiency bounds ≥ 0.999999 (#1162, `reports/i1-catalogue-ball/`).
- Add `nmc_eig(log_likelihood, theta, y, theta_inner)`: nested Monte Carlo EIG estimator in nats with its outer-sample MC standard error, checked against a hand-computed case and the closed-form linear-Gaussian EIG (#1163).
- Add exact A/I CPU vs CUDA evidence on NVIDIA A100-SXM4-40GB (run 6): 5/5 completed pairs with equal ids up to m = 10⁵; CPU/CUDA 12.19× (A) and 13.53× (I) at m = 10⁴, 5.15× (A) at m = 10⁵; I on CPU at m = 10⁵ reached the 2 h pair limit (#1165, `reports/w23-exact-gpu-run6/`).
- Add the ball-grid catalogue section (catalogue v2) to the OEDBench website page, generated by `benchmarks/oedbench/page.py` (#1164).
- Add R `OptimalDesign` 1.0.1 `od_REX` (`t.max = 60`) results on the 45 ball-grid catalogue problems via `r-oracle.yml`: MATCH 45, NO MATCH 0, CERT_VIOLATED 0 (#1172, `reports/i1-catalogue-ball-r/`).
- Add AlgDesign 1.2.1.2 `optFederov` (approximate) results on the 45 ball-grid catalogue problems via `r-oracle.yml`: MATCH 23, NO MATCH 22 (A 15, I 4, D 3), CERT_VIOLATED 0 (#1180, `reports/i1-catalogue-ball-algdesign/`).
- Add `pce_eig(log_likelihood, theta, y, theta_contrast)`: prior contrastive EIG lower bound in nats with its outer-sample MC standard error, checked against a hand-computed case and the closed-form linear-Gaussian EIG; example `examples/pce_eig.py` (#1173).
- Add same-host CPU vs CUDA curves for `approximate_design` (pairwise and away, D and A, p = 10, m = 10⁴–10⁶) on NVIDIA A100-SXM4-40GB: 120/120 PASS, CUDA/CPU median speed 0.56–0.87× at m = 10⁴, 8.62× (D pairwise) to 32.35× (A pairwise) at m = 10⁶, max relative CPU/CUDA value difference 5.5e-12 (#1119, `reports/p5-approx-curves-gpu/`).
- Add `ball_certificate`: dyadic-box Bernstein upper bound for full quadratic D/A/I designs on the closed unit ball, the grid-free counterpart of `box_certificate` (P4 gate §173, #1186).
- Add P5 gate §174 (monotone multiplicative D/A/I rules, [Math] #1108, #1195) and the new `docs/P9_GATE.md` with §175 (standardized maximin D-efficiency over a parameter box, [Math] #1052, #1196).
- Add the ball-grid R runners section (`od_REX` 45/0/0, AlgDesign 23/22/0) to the OEDBench website page (#1198); the technical report records the ball catalogue, `nmc_eig`/`pce_eig` and exact A/I GPU run 6 (#1181).
- Add `approximate_design(method="multiplicative")`: monotone multiplicative D/A/I updates from a uniform start (P5 gate §174, #1214).
- Add `simplex_certificate`: Kuhn-mesh degree-4 Bernstein upper bound for full quadratic D/A/I designs on the standard simplex (P4 gate §173, #1216).
- Add `examples/michaelis_menten_local.py`, the Michaelis–Menten local D-optimum against the §175 closed form (#1215), and P9 gate §176 (relative box bound, Michaelis–Menten maximin over b, [Math] #1052, #1217).
- Add grid-free `ball_certificate` bounds for the 15 quadratic ball-catalogue designs: 15/15 run, D median 0.158 at depth 3, bounds loose at these depths (#1210, `reports/i1-catalogue-ball-cert/`).
- Add CPU vs CUDA A curves after the rank-one A/I away updates on NVIDIA L4 and an m = 10⁷ CUDA probe: 43/52 PASS before the Colab VM was reclaimed, CUDA/CPU 6.09× (A pairwise) and 9.02× (A away) at m = 10⁶, m = 10⁷ D pairwise 78.8 s (#1202, `reports/p5-approx-curves-gpu-run2/`).
- Add `box_lower_bound` in the new module `torchoed.robust`: §175 absolute and §176 relative lower bounds on the standardized D-efficiency over a parameter box (P9, #1230).
- Add `examples/michaelis_menten_maximin.py`, the Michaelis–Menten standardized maximin D-optimal design for b ∈ [1/2, 2]: continuum R = 0.9705556 against 12√2 − 16 = 0.9705627 (§176, #1231).
- Add P5 gate §177 (E-optimal equivalence theorem and extragradient certificate, [Math] #1101), P9 gate §178 (Michaelis–Menten maximin over b ∈ [1/10, 1], [Math] #1052) and the new `docs/P7_GATE.md` with §179 (variational EIG bounds, [Math] #1194) (#1233).
- Add grid-free `simplex_certificate` bounds for the simplex-lattice catalogue: the 10 D and I designs for q = 3–7 keep efficiency ≥ 0.999999 on the continuous simplex; A (basis-dependent) and q = 8 are NOT_RUN (#1235, `reports/i1-catalogue-simplex-cert/`).
- Add the grid-free ball-certificate section to the OEDBench website page (#1232).
- Add CUDA m = 10⁷ run 3 on Tesla T4: 6/9 rows PASS, 3 A rows over the 1200 s row limit; D 115–287 s, A 597–662 s, peak 6.25 GB (#1236, `reports/p5-approx-curves-gpu-run3/`).
- Add `e_optimal_design`: E-optimal approximate designs by Euclidean extragradient with a duality-gap certificate, value ≤ V ≤ upper (P5 gate §177, #1246).
- Add P9 gate §180: game view for finite-scenario standardized maximin D-designs, restricted entropic mirror-prox and the three-candidate Michaelis–Menten oracle ([Math] #1193, #1247).
- Add grid-free simplex certificates to the OEDBench website page (#1249).
- Update the technical report: P5 runs 2–3, grid-free simplex bounds, a new robust and game-theoretic design section, P7 gate §179 (#1250).
- Add P9 gate §181: adaptive entropic mirror-prox backtracking rule with float64 slack (#1251, PR #1257).
- Add `posterior_eig_bound` and `marginal_eig_bound`: variational posterior lower and marginal upper EIG bounds in nats (§179, #1226, PR #1260).
- Add §180 three-candidate Michaelis–Menten oracle tests for `maximin_certificate` and `maximin_design` (#1242, PR #1261).
- Add the runnable `examples/e_optimal_quadratic.py` checking `e_optimal_design` against the §177 quadratic oracle V = 1/5 (#1243, PR #1262).
- Add the runnable `examples/variational_eig_bounds.py` comparing `nmc_eig`, `pce_eig`, `posterior_eig_bound` and `marginal_eig_bound` against closed-form linear-Gaussian EIG (#1255, PR #1263).
- Add CUDA m = 10⁷ run 4 on Tesla T4: remaining 3 A rows 3/3 PASS within the 2400 s row limit, peak 6.17 GB (`reports/p5-approx-curves-gpu-run4/`, #1241, PR #1259).
- Add `e_optimal_design` CPU scaling evidence (§177, d = 2–4, N = 101–1001, `max_iter = 50_000`): only d = 2, N = 101 certifies (48 439 iterations, 32.1 s); larger N or d hit `max_iter` with `efficiency_bound` down to 0.931982 at d = 4, N = 1001 (`reports/p5-e-optimal-cpu/`, #1253, PR #1280).
- Add `maximin_design(method="mirror_prox")`: adaptive entropic mirror-prox for standardized maximin D-designs (§180–§181, #1254, PR #1279).
- Add `gradient_design`: projected Adam ascent over continuous designs on a box (#1265, PR #1281).
- Add `e_optimal_design` same-host CPU vs CUDA on NVIDIA L4 to N ≈ 10⁶: 12/12 rows PASS, CUDA/CPU 9.24× (quadratic) and 10.71× (random p = 10) at N ≈ 10⁶ (#1268, PR #1285).
- Add Week 23 frozen held-out H63–H65 run once as-is: 2/3 MATCH (#877, PR #1282).
- Adopt Scientist decisions in docs: modular architecture (`docs/MODULAR_ARCHITECTURE.md`, PR #1286) and post-P10 phases P11–P17 (PR #1287).
- `examples/gradient_bayes_quadratic.py`: `gradient_design` on Bayesian D for quadratic regression reaches ½ log 26 (5/8 starts; 3/8 stop at the classical local optimum ½ log 24), matching a 201-grid brute force (#1270, PR #1316).
- `examples/gradient_pce_decay.py`: `gradient_design` on a common-random-number PCE-EIG objective for exponential decay, x = 0.9168 vs 501-grid argmax 0.92 (#1271, PR #1317).
- Modular architecture slice M1a: information assembly moved to `torchoed/operators/information.py`, legacy imports unchanged; import-policy test recursive (#1289, PR #1313).
- Gate text committed: I §182 (#1273, PR #1311), P5 §183 (#1275, PR #1310), P9 §185–§187 and §189 (#1303, PR #1315); website `maximin_design` entry documents `method="mirror_prox"` (#1269, PR #1314).
- `e_optimal_design(method="adaptive")`: §183 (a) adaptive Euclidean extragradient; f = (1, x, x²), tol = 1e-3: 101 points 48 439 → 2 772 iterations; 1001 points certifies 0.999000 in 2 835 iterations where the fixed step stops at max_iter (0.998938) (#1276, PR #1331).
- `torchoed.certificates.screening.screen_d`, `screen_maximin`: §189 safe candidate screening for D and finite-scenario maximin D designs; quadratic 201-grid screens 98.5 % at the optimum (#1319, PR #1332).
- `torchoed.robust.box_hessian_bounds`: §185 closed-form Hessian bounds for `box_lower_bound` (Michaelis–Menten, Emax, exponential decay, logistic) (#1322, PR #1334).
- Modular slice M4a: `torchoed.criteria` is a package (`criteria/optimality.py`), imports unchanged (#1294, PR #1330).
- Gate text committed: P5 §184, §188, §190, §191 (#1293, PR #1329).
- `torchoed.kiefer_certificate`: §184 Kiefer Φ_q (q ≤ 0) value, sensitivities, efficiency bound, dual and upper bound (#1295, PR #1344).
- `e_optimal_design(method="entropic")`: §183 (b) entropic mirror-prox; f = (1, x, x²), tol = 1e-3: 956 / 1318 / 1570 iterations at 101 / 1001 / 10 001 points vs adaptive 2772 / 2835 / 5454; cubic 1001 points 129 554 vs adaptive 5956 (#1277, PR #1346).
- `torchoed.certificates.screening.screen_kiefer`, `screen_e`: §190 safe screening for Φ_q (q < 0) and E (G = 0) (#1324, PR #1347).
- Modular slice M5a: linear exchange internals in `torchoed/solvers/exact.py`, imports unchanged (#1290, PR #1343).
- Reports: multiplicative vs away CPU/CUDA to m = 10⁶ on Tesla T4 — away 10.9 s vs multiplicative 156 s (D, CUDA, 10⁶) (#1328, PR #1345); Michaelis–Menten wide-box maximin FW vs mirror-prox vs screened FW, best R gap 2.07e-4 within 60 s (#1320, PR #1349).
- Gate text committed: P5 §192 (#1335, PR #1348).
- Modular slices: M1b `operators/low_rank.py` and `operators/projections.py` (#1336, PR #1365); M5b `solvers/structured.py` and shared exact helpers in `solvers/exact.py` (#1296, PR #1369); M6 `solvers/gradient.py` (#1299, PR #1367); imports unchanged.
- Top-level exports `screen_d`, `screen_maximin`, `screen_kiefer`, `screen_e`, `box_hessian_bounds` with return-key snapshots and website entries (#1339, PR #1366).
- `torchoed.solvers.kiefer.kiefer_design`: §188/§191 monotone multiplicative Φ_q (q < 0) optimizer with the §184 certificate; quadratic 101-point grid certifies 1 − 1e-6 in 13 689 (q = −1/2) / 18 566 (q = −2) iterations (#1323, PR #1372).
- `torchoed.solvers.kl_robust.kl_robust_design`: §186 KL-ambiguity robust D-efficiency by projected supergradient with the U_ρ certificate (#1325, PR #1371).
- Add a BoTorch example: the latent posterior covariance of a fixed-hyperparameter `SingleTaskGP` feeds `information_batch`, checked against a dense GP covariance and exact enumeration, with an optional `botorch` CI job (#1088).
- Add `docs/MIGRATION.md`: migration notes for 0.x code, linked from `docs/API_POLICY.md` (#1092).
- Add an Ax example: Ax `Client` holds the trials and data, a fixed BoTorch GP gives the latent posterior covariance and `information_batch` chooses each batch, checked against a dense GP covariance and exact enumeration, with an optional `ax` CI job (#1100).
- Add `maxdiff_information`: sequential and paired best–worst (MaxDiff) information, and `model=` in `choice_error` and `choice_design` (§171, #1099).
- Add the runnable `examples/maxdiff_choice_design.py`: MNL, sequential and paired D-optimal choice designs, checked against a score-enumeration oracle (#1107).
- Add `approximate_design(method="away")`: away-step Frank–Wolfe with exact line search and drop steps (§172, #1105), rank-one D inverse updates between fresh refreshes (#1112), rank-one A/I inverse and sensitivity updates between fresh refreshes (#1118), and the runnable `examples/away_step_design.py` (#1111).
- Gate text committed: P5 §193, P9 §194–§195, P7 §196 (#1355, PR #1368); P9 §197, P8 §198 (#1373, PR #1382); P7 §199 (#1385, PR #1399).
- Modular slice M2: `_maximin_evaluate` → `certificates/robust.py`; imports unchanged (#1337, PR #1395).
- `kl_robust_design(method="mirror_prox", tol=...)`: §194 entropic mirror-prox with a KL-ball nature prox; Michaelis–Menten gap ≤ 1e-4 in 2463 (ρ = 0.01) / 2820 (ρ = 0.1) iterations, where 20 000 supergradient steps leave 0.26 / 0.30 (#1358, PR #1384).
- `torchoed.robust.box_affine_bound`: §197 piecewise-affine second-order box lower bound on standardized maximin D-efficiency; float64 bounds, not interval certificates (#1374, PR #1396).
- `screen_kiefer` uses the §193 rules (r = 1 Loewner rule and the ℓ-improved all-r rule); q = −1 test path screens 570 candidates vs 134 under §190 (a) (#1357, PR #1397).
- `torchoed.bayes.policy_eig_bounds`: §196 sequential PCE/NMC bounds on total EIG of adaptive policies with batch SEs (#1359, PR #1398).
- GPU report `reports/p5-e-optimal-entropic-gpu` on NVIDIA L4: `e_optimal_design` 12/12 CUDA rows certify 0.999 up to N = 10⁶; at N = 10⁶ entropic is 15.8× faster than adaptive on p = 3 (99.6 s vs 1569 s), adaptive faster on p = 10; CPU/CUDA certificates agree to 6.9e-10 (#1364, PR #1383).
- Gate text committed: P5 §200, P7 §201 (#1400, PR #1408).
- `torchoed.solvers.sensor.sensor_placement`: §198 (a) small-side relaxed D-optimal pairwise solver with Frank–Wolfe gap certificate; §198 (e) exact oracle (m = 4, k = 2, tol = 1e-12) certifies in 38 iterations vs > 10 000 with plain FW (#1375, PR #1406).
- `torchoed.solvers.policy.spce_policy_design`: §199 (a) pathwise sPCE adaptive policy trainer with Adam and fresh-draw `policy_eig_bounds` evaluation (#1388, PR #1407).
- GPU report `reports/p5-away-1e7-gpu` on NVIDIA L4: away-step D/A/I CUDA/CPU speedups at 10⁶ are 2.91× (D), 8.86× (A) and 8.94× (I); at 10⁷ D median 126.7 s (2/3 seeds), A 935.6 s (1/3) and I 944.6 s (1/3) (16/21 PASS before VM reclaim; #1394, PR #1410).
- `approximate_design(screen_every=k)`: §189 safe D screening inside multiplicative solver; N = 10⁵, p = 10, tol = 1e-6 CPU time drops from 22.204 s (`screen_every=0`, 4433 active) to 0.574 s (`screen_every=10`, 34 active) (#1338, PR #1411).
- `torchoed.robust.box_maximin_design`: §195 (b) + §197 branch-and-bound standardized maximin D-optimal design over parameter boxes (#1389, PR #1412).
- Top-level exports batch 2: `kiefer_design`, `kl_robust_design`, `policy_eig_bounds`, `box_affine_bound`, `sensor_placement` (#1376, PR #1419).
- Modular slice M3c: `e_optimal_design` → `solvers/e_optimal.py`; imports unchanged (#1377, PR #1424).
- `sensor_logdet_bounds` and `sensor_gap_bound`: §198 (b)–(d) matrix-free Lanczos/CG certificates; n = 10⁶, m = 50, k = 10 CPU: `sensor_gap_bound` 6.09 s, `sensor_logdet_bounds` (64 probes, 10 Lanczos steps) 17.36 s (#1390, PR #1423).
- `box_affine_bound(whiten=True)` and `box_maximin_design(whiten=True)`: §202 whitened box enclosure; #1389 instance drops from 218 to 32 boxes (14.6 s → 2.3 s) (#1414, PR #1454).
- `torchoed.solvers.sampling.sampling_time_design`: §203 D-optimal sampling times with continuous-time grid-to-continuum certificate (#1421, PR #1455).
- Top-level exports batch 3 (`spce_policy_design`, `sensor_logdet_bounds`, `sensor_gap_bound`, `infonce_eig_bound`, `nwj_eig_bound`, `box_maximin_design`) with website entries and `kiefer_design(method="away")` line (#1415, PR #1460).
- Modular slice M3b: maximin family relocated to `solvers/maximin.py`, `efficient_rounding` to `solvers/approximate.py`; no behaviour change (#1391, PR #1456).
- CI: add `pages` concurrency group to `.github/workflows/pages.yml` to prevent overlapping Pages deploy collisions (#1453, PR #1458).
- Report: I1 §182 Taylor vs Bernstein `ball_certificate` on 15 quadratic designs — L = 6 medians D 0.563 / A 0.473 / I 0.604 on 3/5 completed sizes, none ≥ 0.99 (#1392, PR #1457).
- Gate text committed: P9 §204 (#1426, PR #1440), P8 §205 (#1427, PR #1441), P7 §208 (#1442, PR #1459).
- Gate text committed: P9 §206, P8 §207, P8 §209, P9 §210 (PR #1467).
- `box_hessian_bounds(metric=C)` and metric whitening (§204, PR #1469).
- `torchoed.solvers.sensor.sensor_round`: §205 greedy logdet rounding with certified gap (PR #1470).
- `torchoed.solvers.policy.infonce_policy_design`: §208 InfoNCE adaptive policy trainer with fresh-draw `policy_eig_bounds` evaluation (PR #1471).
- `approximate_design(method="away", screen_every=k)`: §189 safe D screening inside away-step Frank–Wolfe; N = 10⁵, p = 10: 5.74 s → 1.28 s with identical iterations and value (PR #1472).
- `examples/poisson_sensor_placement.py`: 2D Poisson PDE sensor-placement example (n = 576, relaxed Ψ 0.76044, top-10 rounded 0.75961 vs random best 0.63094; PR #1474).
- GPU report `reports/p5-screened-gpu` on Tesla T4: m = 10⁶ multiplicative CPU/CUDA 5.14×, away D m = 10⁷ 150.6 s; screening rows BLOCKED by the `weighted_information` element-budget bug (fix #1475; PR #1468).
- Gate text committed: P8 §211, P9 §212, new `docs/P10_GATE.md` §213 (PR #1493).
- `sensor_placement` O(m²) rank-2 Woodbury steps with fresh refactorization (n = 10⁴, m = 500, k = 50: 308.8 s → 36.4 s, identical 938 iterations; PR #1491).
- `torchoed.operators.population.population_fim`: §207 FO population Fisher information (full and reduced FO; PR #1487).
- `torchoed.certificates.sensor.sensor_a_certificate`: §209 matrix-free A-optimal sensor certificate (CG gradient intervals, one-sided Hutchinson bound; PR #1488).
- Top-level exports batch 4: `sampling_time_design`, `sensor_round`, `infonce_policy_design` (PR #1495).
- `box_hessian_bounds(metric=C)` for Emax and logistic models (§206, PR #1490).
- `torchoed.solvers.regret.regret_robust_design`: §210 minimax-regret / relative-efficiency robust A/I designs via mirror-prox with a certified gap (PR #1489).
- `torchoed.solvers.input_design.input_spectrum_design`: §211 D-optimal input spectra for SISO output-error models (multiplicative rule, efficiency bound; PR #1507).
- `torchoed.group_sequential.group_sequential_bounds`, `group_sequential_power`, `group_sequential_inflation`: §213 alpha-spending group-sequential bounds (Lan–DeMets OF/Pocock, Hwang–Shih–DeCani; PR #1508).
- Gate §214 and `torchoed.solvers.sensor.sensor_a_placement`: A-optimal sensor placement with greedy/top-k + 1-swap rounding and bounds (PR #1509).
- `torchoed.power.power_means`, `power_proportions`, `cohen_h`: power and sample size for means (noncentral t) and proportions (PR #1510).
- Gate §215 and `torchoed.robust.box_a_bound`: A-efficiency lower bound over parameter boxes (PR #1513).
- Evidence: PopED 0.7.0 FO FIM match via `r-oracle.yml` run 48661282545 — reduced FO = PopED type 1 (max rel. Δ 7.3e-11), full FO = type 0 (4.4e-9), [p8-poped-fo](reports/p8-poped-fo/) (PR #1511).
- P8 `population_design` checked with PopED 0.7.0 FIMs via `r-oracle.yml` (run 48907976868): FIMs agree to 4.49e-11 on all 56 three-sample schedules; equivalence gap max tr(M⁻¹I_g) − p = 4.84e-6 ≤ 1e-5·p; optimum the single schedule (0.25, 1, 2), log det within the certified tolerance (efficiency bound 0.9999990320) ([p8-poped-design](reports/p8-poped-design/), PR #1638).
- `torchoed.randomization.block_randomization` / `stratified_randomization`: permuted-block and stratified randomization (PR #1514).
- `torchoed.selection.select_subset`: D-optimal subset selection on embeddings (greedy + 1-swap, relaxed Frank–Wolfe upper bound; §198 (d)/§205, PR #1515).
- Top-level export batch 5: `population_fim`, `sensor_a_certificate` (PR #1516).
- `torchoed.solvers.wasserstein.wasserstein_nature` / `wasserstein_robust_design`: §212 Wasserstein-robust designs (exact nature LP by breakpoints, projected supergradient, averaged upper bound; PR #1529).
- Gate §216 and `torchoed.always_valid.always_valid_test` / `msprt_tau2`: mixture-SPRT always-valid p-values and confidence sequences (PR #1531).
- Frozen P10 data-selection benchmark spec (`docs/P10_SELECTION_BENCHMARK.md`; PR #1533).
- Gates §218, §219, §221 committed to `docs/P10_GATE.md` (PR #1551).
- `box_maximin_design(criterion="A")`: maximin A-efficiency branch-and-bound using the §215 bound (PR #1517).
- `torchoed.solvers.population_design.population_design`: D-optimal population PK/PD sampling schedules (§207 (b), multiplicative rule with efficiency bound; PR #1534).
- Gate §217 and `input_spectrum_design(criterion="L")`: L/c-optimal input spectra (Frank–Wolfe with line search, efficiency bound; PR #1547).
- `select_subset(criterion="V")`: §219 V-optimal subset selection (greedy + exact swaps, Frank–Wolfe certificate; PR #1554).
- `approximate_design(method="mirror")`: Burg-entropy mirror descent for D and A with the §220 step, Newton normaliser, A backtracking and equivalence-theorem efficiency bound (§220, PR #1564).
- `always_valid_bernoulli`: exact Beta-mixture always-valid test and confidence sequence for two Bernoulli arms from discordant pairs (§221, PR #1552).
- `ancova_power` and `cuped_estimate`: ANCOVA/CUPED power with k covariates (Gauss–Jacobi quadrature over the covariate Beta law) and the regression-adjusted estimate with exact t p-value (§218, PR #1553).
- `dpp_batch`: exact dual k-DPP sampling on embeddings, conditioning on a labelled set and greedy MAP with certificates (§222, PR #1565).
- `group_sequential_futility`: binding and non-binding β-spending futility bounds with the maximum information (§223, PR #1567).
- `sensor_a_certificate(probe_batch=...)`: Hutchinson probes processed in batches, about 4 GB peak instead of about 27 GB at n = 2.5·10⁵ (PR #1568).
- Top-level export batch 6: power, group-sequential, regret, sensor A, box A, input-design and population-design names, with return-key snapshots and website API entries (PR #1549).
- `always_valid_bernoulli_plan` — exact power, sample size and expected pairs for the §221 test (§224, PR #1581).
- `wasserstein_robust_design(method="mirror_prox")` — §225 mirror-prox with certified duality gap (PR #1582).
- Top-level export batch 7 (`always_valid_bernoulli`, `ancova_power`, `cuped_estimate`, `dpp_batch`, `group_sequential_futility`; PR #1580).
- `approximate_design(criterion="A", screen_every=...)` — A-criterion safe screening (§190) for the multiplicative and away-step methods, and an adaptive screening interval (doubles after a pass that removes nothing) for D and A (PR #1569).
- `wasserstein_robust_design(method="mirror_prox")` — adaptive backtracking step by default (§227); on the §225 (g) instance at ε = 0.25 the certified gap is 1.63e-3 against 3.20e-2 with the fixed step (PR #1598).
- `sensor_logdet_bounds(probes=None, gaussian=...)` — §228 certified Bernstein probe count with Gaussian or Rademacher probes: 1624 Gaussian probes instead of 4000 at η = 0.1, δ = 0.05 (PR #1599).
- `spce_policy_design(betas=..., lr_gamma=..., lr_decay_every=...)` — Adam betas and step learning-rate decay; defaults unchanged (PR #1600).
- `always_valid_ttest` — always-valid sequential t-test for an unknown-variance Gaussian mean (scale-invariant mixture e-process, §226), with anytime-valid p-values and a confidence sequence; `effect=`/`horizon=` tuning of the mixture variance (PR #1597).
- `sensor_a_certificate(gamma_trace_lower=...)` — §229 certified one-sided Bernstein probe count when `probes=None` (e.g. 2397 → 1319 Rademacher probes at ρ = 1, 879 at ρ = 2/3); explicit `probes=` unchanged (PR #1612).
- Modular-architecture slices (internal, no API change): M2b (box certificates → `certificates/robust.py`, `box_maximin_design` → `solvers/maximin.py`; PR #1613), M4b (continuous enclosures → `certificates/continuous.py`; PR #1614), M5c (exchange family → `solvers/exchange.py`; PR #1617), M5d (multiplicative / Burg mirror updates → `solvers/multiplicative.py`; PR #1636), M3g (`efficient_rounding` → `certificates/rounding.py`; PR #1639), M5e (finite-candidate dual floor → `certificates/finite.py`; PR #1651), M3h (finite-scenario mirror-prox → `solvers/mirror_prox.py`; PR #1664), M1c (floor-clipped KL prox → `operators/projections.py`; PR #1684).
- `dpp_batch(ridge=λ)` — ridge k-DPP (L = XXᵀ + λI) exact sampling via the §230 mixture, log-normalizer, and greedy MAP with certificate; `ridge=0` unchanged (PR #1618). Top-level exports `always_valid_bernoulli_plan`, `always_valid_ttest` (PR #1620).

### Fixed

- Stop quantile bisection at float64 fixed points to speed up F/t quantiles (#759).
- Restore two UTF-8 docstring lines in `approximate.py` (#855).
- Place exact-design floating identities on the operand device (#878).
- Renormalize `maximin_design` weights after every step and return the certificate multipliers `lam` (#973).
- Move CPU-drawn unstructured exact-design starts to the feature device, fixing A/I on CUDA (#974).
- Screening helpers `screen_d`/`screen_maximin`/`screen_kiefer`/`screen_e` no longer go through the `weighted_information` 10⁶-element budget; `screen_every` works for m·p > 10⁶ (#1475, PR #1492).
- `regret_robust_design` default `delta = 1e-8` with the gap including the restriction cost, `B[s]` shape check; `sensor_a_placement` exact fallback for tiny-σ swaps (PR #1532).

### Evidence

- ICAOD 1.0.2 Michaelis–Menten continuum re-scores 0.977990 and 0.839225 both match §231; direct fixed-design efficiency 1 (PR #1662).
- §231 Michaelis–Menten reproduction: two of three finite-scenario runs match, while all budget-limited box runs are NO MATCH and do not certify the continuum (PR #1654).
- §233 theophylline sampling-time reproduction: four of six schedules match, with D-efficiency at least 0.99999 (PR #1652).
- §235 exponential-decay maximin reproduction: zero of six runs match under the declared budgets (PR #1671).

- Screened multiplicative/away D on CUDA (NVIDIA L4) to m = 10⁷ — 18/18 PASS, |Δ value| ≤ 1.04e-11, m = 10⁷ multiplicative 24.0× and away 2.69× faster with screening; CPU beats CUDA once ~40 rows remain ([p5-screen-gpu-2](reports/p5-screen-gpu-2/), PR #1530).
- gsDesign 4.0.0 boundary/inflation match via `r-oracle.yml` run 48694379935 — 5/5 MATCH, max |Δ bound| 9.3e-7 (gsDesign tol 1e-6; independent recursion agrees with TorchOED to 1.7e-11), [p10-gsdesign](reports/p10-gsdesign/) (PR #1535).
- Frozen P10 data-selection benchmark S1–S4 run once — `select_subset` highest Ψ on 4/4, test-MSE rank 2/3 on S1–S2 (k-center better) and 1/3 on S3–S4, [p10-selection-bench](reports/p10-selection-bench/) (PR #1550).
- Record `maximin_design` versus ICAOD 1.0.2 `minimax` on Michaelis–Menten: certificate 0.9999990 ≥ 1 − 1e-6; ICAOD side NOT_RUN in all three attempts (#916).
- Record the partial CPU `maximin_design` scaling curve: 14/54 calls in 30 min, one weight-sum error fixed by #973 (#888).
- Record `maximin_design` on Michaelis–Menten and Emax applications (#944).
- Record exact-design CUDA device failures and bounded CPU evidence (#879).
- Record the isolated CPU `maximin_certificate` cost curve (#910).
- Record the ICAOD 1.0.2 `minimax` free-point probe: NOT_RUN (#957).
- Record ICAOD 1.0.2 `locally` Michaelis–Menten designs (K = 0.5, 2) and the `minimax` retry with them: NOT_RUN, efficiency value above one (#941).
- Record the agricolae 1.3-8 `design.alpha` error probe: all five calls fail (#913).
- Record standardized maximin certificates of the W22 production shared-prior designs (#885).
- Record blocked `optimal_design` BIBD and alpha-size reuse checks: NOT_RUN, the exact-ID path cannot replicate treatments (#886, #887).
- Freeze agricolae 1.3-8 `design.bib`/`design.alpha` references and the ICAOD 1.0.2 `minimax` documentation probe (#890, #875).
- Record frozen W22 held-out H60–H62: 3/3 MATCH (#864).
- Record Tesla T4 same-host shared-prior D CPU/CUDA curve; CUDA slower at both measured sizes (#838).
- Record production shared-prior D/A/I versus frozen ICAOD 1.0.2: 3/3 MATCH (#840).
- Freeze ICAOD 1.0.2 discrete-prior logistic D/A/I reference outputs (#833).
- Record frozen W21 held-out H57–H59 versus R `od_REX`: 3/3 MATCH (#689).
- Record CUDA A/I full calls at equal partial quality (#822).
- Record published ICAOD logistic local-design comparison (#805).
- Record Michaelis–Menten local-design comparison with R `OptimalDesign` (#796).
- Record bounded partial warm/cold replicated D evidence (#746).
- Record independent CPU reproduction after the `approximate_design` solve change (#758).
- Record frozen F and t deep-tail comparison against R (#722).
- Record independent CPU reproduction of W21 approximate-design and rounding reports (#716).
- Record partial T4 CUDA triangular-solve isolation evidence (#708).
- Record T4 per-iteration timings and blocked CUDA profile at 10⁶ candidates (#704).
- Record blocked L4 per-iteration approximate-design evidence (#698).
- Record partial L4 approximate-design CPU/CUDA scaling curve (#694).
- Freeze R efficient-rounding reference outputs (#684).
- Record D-optimal exchange scaling and scan-count benchmarks (#675).
- Freeze R OptimalDesign D/A/I approximate-design reference outputs (#672).
- Record frozen H55–H56 Studio comparison evidence (#668).
- Record blocked `optimal_design` on nine classic BIBD sizes (#942).
- Freeze crossdes `williams()` R references for t = 2..9 (#958).
- Record exact A/I CUDA run 4 on NVIDIA L4 (#991).
- Record FP32/TF32 `approximate_design` GPU runs 1–16: runs 1, 7 and 16 partial and BLOCKED, the others NOT_RUN with no suitable GPU allocated; run 16 on NVIDIA A100 completed 28 of 30 paths, all at the float64 target, and FP32/TF32 search plus the float64 warm finish took 8.8× (D) and 15.6× (A) the float64 time (#741).
- Record idefix 1.1.0 `CEA` oracle runs: run 1 NOT_RUN (source install failed), run 2 ran but the probe captured an empty design, run 3 captured the 16 × 7 design with DB-error 2.01203500863872, equal to `choice_error` (#1017, #1026, #1030).
- R `pwr` 1.3-0 via `r-oracle.yml` (run 48737299862): 6/6 MATCH for t-test and proportion power and sample size, [p10-pwr](reports/p10-pwr/) (PR #1566).
- R `gsDesign` 4.0.0 test.type 3/4 futility via `r-oracle.yml` (run 48744501833): 3/4 MATCH (≤ 5.2e-7); case (b) differs by 1.7e-5 as-is, and gsDesign's own (b) bounds miss its own α-spending by 8.8e-7 (≤ 1.7e-8 in the other cases), [p10-gsdesign-futility](reports/p10-gsdesign-futility/) (PR #1570).
- P8 exit — 10⁶-parameter sensor placement with certified D/A bounds on Tesla T4, 0.74 CU, 1031.89 s, N = 40 dense checks 6/6 CONTAINS, n = 10⁶ `efficiency_lower` 0.998898 ([p8-sensor-1e6](reports/p8-sensor-1e6/), PR #1579).
- P7 DAD location finding (K = 2, T = 30) on NVIDIA L4 — NO MATCH as-is: sPCE 5.038 ± 0.047 vs published 10.926 ± 0.036; Random baseline 8.270 ± 0.042 matches the published 8.303 ([p7-dad-location](reports/p7-dad-location/), PR #1586).
- Frozen P10 data-selection benchmark S1–S4 ridge k-DPP columns: DPP-MAP Ψ rank 2/5, 2/5, 2/5, 1/5; k-DPP sampling mean Ψ above Random on 4/4 ([p10-selection-bench-dpp](reports/p10-selection-bench-dpp/), PR #1621).
- P7 DAD location finding run 2 with the paper optimizer on Tesla T4: sPCE 10.488 ± 0.043 vs published 10.926 ± 0.036, NO MATCH as-is (training collapse removed; [p7-dad-location-2](reports/p7-dad-location-2/), PR #1619).

### Docs

- Gates §226 (PR #1597) and §229 (PR #1612) committed byte-identically.
- Update the homepage version to 0.10.0 in four languages (#922).
- Commit the §165 n-run rounding gate (#970).
- Note the CPU `torch.Generator` requirement for CUDA candidates (#943).
- Commit the §163 smoothed Frank–Wolfe maximin optimizer gate and freeze H64/H65 (#883).
- Add the Week 22 technical-report section and record #860/#861 in the matrix and reports index (#873, #867).
- Record W21–W22 changes in CHANGELOG (#872).
- Expose the shared-prior API guide (#850).
- Commit the Week 23 goal (#863).
- Add Simplified Chinese, French and German homepages (#858).
- Commit verified standardized maximin D/A/I certificates (§161–§162, #852).
- Commit finite-prior solver and Monte Carlo evaluation gate (§158–§160, #836).
- Add the fixed-design prior uncertainty example and A/I Monte Carlo errors (#839, #844).
- Expose exact Emax/exponential and verified logistic local-design examples (#825, #817).
- Document replicated D polishing (#790).
- Record W21 changes in CHANGELOG and index `w21-repro-ag` (#757).
- Record W21 CUDA triangular-solve finding in the capability matrix (#723).
- Index three W21 GPU report directories in `reports/README.md` (#717).
- Record P5 reuse-first roadmap amendment (#706).
- Index partial approximate-design GPU curve report (#697).
- Align efficient-rounding gate and completion status in docs (#693).
- Record P3 methods and external references in capability matrix and roadmap (#690).
- Add initial approximate-design and rounding entries to CHANGELOG (#687).
- Add approximate designs and efficient rounding documentation guide (#683).
- Separate GitHub Pages docs build and deploy jobs (#674).
- Commit Week 21 goal and held-out status (#671).
- Gate sections §222 (dual k-DPP batch selection) and §223 (group-sequential futility) committed byte-identically (PR #1563); §220 committed with PR #1564.
- Runnable example `examples/data_selection.py` (D/V subset, k-DPP, k-center, random; PR #1585); gates §224 (PR #1581) and §225 (PR #1582) committed byte-identically.
- Runnable example `examples/ab_test_platform.py` (power, CUPED, stratified randomization, group-sequential and always-valid monitoring; PR #1584); gates §227 (PR #1598) and §228 (PR #1599) committed byte-identically.
- Gate §230 committed byte-identically (PR #1618).

## [0.10.0] — 2026-11-28

### Added

- Add `residual_bootstrap` percentile intervals and `fit_least_squares_batched` coefficients and SEs (§143–§144).
- Add the `torchoed-studio` 0.1.0 package: design and analysis workflow JSON API, static PWA page, and replay demo on the docs site.
- Add Derringer–Suich desirabilities and a CPU float64 autograd BFGS box maximiser (§140–§142).
- Add `predict_least_squares` intervals and `prediction_trace` effect data using the saved OLS QR factor (§139).
- Add `fit_reml` for CPU float64 random-intercept REML: coefficients, SEs, Satterthwaite df and variance components (§136–§138).
- Add `fit_least_squares` for least-squares analysis of one or more responses: coefficients, SEs, t tests, sequential F tests, lack of fit and residual diagnostics (§123–§124).
- Add `covering_array`: optimal binary strength-2 and prime-power index-1 families, and the deterministic general family H for strength 2/3, 2 ≤ v ≤ 6, k ≤ 100 (not optimal in general; §131–§135).
- Add `orthogonal_array` for strength-2 GF(q), mixed-level replacement and Plackett–Burman arrays.
- `mixture_vertices` accepts general linear constraints, including ABCD regions, and exact face centroids (§126–§127).
- A/I two-swap search keeps candidate screening on large candidate sets by bounding its workspace; k = 5 quadratic, n = 42, m = 5·10³ now finishes on CPU (#527, #531).

### Fixed

- Fix: Studio ANOVA tests each factor and interaction as one term, as R `anova` does.

### Known limitations

- Design search and analysis are CPU float64; GPU bootstrap measured slower than CPU (`reports/w19-bootstrap-gpu`).
- The API is experimental.
- `torchoed-studio` is not published: install from the repository. Live hosting is planned for P4 (Scientist decision 2026-11-28, 2A).
- Statistics-package adapters are not built (PyStatistics BUILD, #567).
- Real PyPI publication requires the Scientist.

## [0.9.0] — 2026-11-21

### Added

- Support fixed-run augmentation for split-split-plot and strip-plot D/A/I designs (#488).
- Add strip-plot GLS diagnostics and crossed containment power (§117–§118).
- Add nested split-split-plot GLS diagnostics and containment power (§114–§115).
- Add `glm_power` for batched logistic and Poisson Monte Carlo Wald power (P2 gate §111–§112, #472).
- Add exact minimum-aberration regular factorials and blocks unconfounded with main effects and two-factor interactions (#469).
- Add CPU float64 strip-plot D/A/I search with crossed row/column labels and a conservative OLS efficiency floor (#463).
- Add split-split-plot D/A/I designs via optimal_design(subplots=..., subplot_hard=..., eta_sub=...): closed-form nested GLS information, rank-2 within-subplot exchanges, subplot and whole-plot relabels, OLS dual efficiency floor (P2 gate §102–§103, #459).
- Add compare_designs(F, designs, ...): relative total-information D/A/I/G efficiencies, per-coefficient power and fraction-of-design-space quantiles for two or more designs; integer entries are run sizes searched with optimal_design (sample-size explorer) (P2 gate §99–§101, #441).
- Add model-robust D designs via optimal_design(models=..., model_weights=...): weighted geometric mean of per-model D-efficiencies with robust and per-model dual efficiency floors (P2 gate §96–§98, #436).
- Add "If Possible" terms: Bayesian D and I designs via optimal_design(if_possible=..., tau=...) with DuMouchel–Jones scaling and Bayesian dual efficiency floors (P2 gate §93–§95, #433).
- Add constrained `fast_flexible_filling` with Sobol candidates, Lloyd clusters and MaxPro point choice.
- Add uniform (CD2) Latin hypercubes and shared `space_filling_diagnostics`.
- Add midpoint maximin and MaxPro `lhs` modes with batched column swaps, restarts and optional iteration limit.

Docs: add benchmarks and validation page.
Docs: new README and Material-themed documentation site.

### Fixed

- Fix `glm_power` rejecting a CUDA generator created without a device index (#510).
- Fix the `lhs` swap search so `mode="uniform"` always terminates: a swap must lower the objective by more than `1e-12` times its current value (P2 gate §92, #411).

### Known limitations

- CPU float64 only for design search. The API is experimental.
- Non-box mixture regions, orthogonal / covering arrays and hard-to-change covariates are not supported (Scientist decision pending, #516 G1).
- A/I GPU timing has not been measured.
- Real PyPI publication requires the Scientist.

## [0.8.0] — 2026-11-19

### Added

- Evaluate a given design with `fixed_ids` of length `n` (§80, #332).
- Add uncentred VIFs for mixture and mixture-process diagnostics via `centered=False` (#327).
- Add diagnostics and containment-df t/F power for whole plots nested in fixed blocks (#325).
- Add alias-penalised D search, alias traces and a D-efficiency floor (#322).
- Add covariate-adjusted design diagnostics, prediction variance and t/F power (#318).
- Add compound D/A/I log-efficiency search with a dual efficiency floor (#314).
- Add fixed per-run covariates to certified D/A/I search, preserving run order (#310).
- Add `mixture_process_features` for certified mixture-process D/A/I designs (#306).
- Add effect-group F-test power to `design_diagnostics(groups=...)` (#302).
- Support nested whole plots in fixed blocks for D/A/I, augmentation and dual floors (#297).
- Add standalone G, V and I criterion functions (#290).
- Add `scheffe_features` and certified optimal mixture D/A/I designs on constrained candidates (#284).
- Add `simplex_centroid` and exact box-constrained `mixture_vertices` with face centroids (#281).
- Add `central_composite` and `box_behnken` for coded quadratic response-surface designs (#258).
- Extend `box_behnken` to 6 and 7 factors using frozen rsm designs (#262).
- Add `plackett_burman` for balanced two-level screening designs with 4 to 48 runs in multiples of four (#255).
- Extend `definitive_screening` to 3–20 and 23–30 factors using Paley and doubled-Paley conference matrices (#248).
- `fractional_factorial` constructs regular two-level designs from unsigned generators.
- `fractional_factorial_generators` looks up generators by factor and run count from the frozen FrF2 catalogue.
- `fold_over` reverses all factors or a single factor in the added runs.
- `word_length_pattern` computes the generalized word-length pattern for two-level designs, and `design_diagnostics(..., alias=…)` reports omitted-term aliasing for unstructured designs.

### Known limitations

- CPU float64 only for numerical acceptance. The API is experimental.
- Non-box mixture regions are not supported.
- Split-split-plot and GLM power are not built.
- Published-example matches: in progress (Week 12 consolidation).
- Real PyPI publication requires the Scientist.

## [0.7.0] — 2026-11-16

### Added

- `jacobian_features` builds model Jacobians for design (#182, [API](website/api.md)).
- `next_batch` and a simulated closed-loop example (#184, #186, [guide](website/closed_loop.md)).
- `optimal_design(..., blocks=…)` supports fixed block sizes (#195, [guide](website/industrial.md)).
- `definitive_screening` constructs definitive screening designs (#198, [API](website/api.md)).
- `design_diagnostics` reports design correlations, VIFs and prediction variance (#200, [guide](website/industrial.md)).
- Split-plot D design with `whole_plots=`, `hard=` and `eta=` (#205, [guide](website/industrial.md)).
- `simplex_lattice` constructs mixture candidate sets (#208, [API](website/api.md)).
- Per-coefficient power in `design_diagnostics(..., effect=, alpha=)` (#210, [guide](website/industrial.md)).
- Industrial DOE guide with runnable examples (#216, [guide](website/industrial.md)).
- [Published skpr split-plot comparison report](reports/w8-skpr/summary.md) (#220).

### Changed

- A/I two-swap screening and pruning (#134–#172).
- Engine consolidation preserved outputs and reduced `src/` from 1914 to 1898 lines, missing the ≤ 1874 target (#218).

### Known limitations

- CPU float64 only for numerical acceptance. The API is experimental.
- Split-plot and blocks support D only.
- Split-plot vs skpr: one published skpr 1.9.2 example compared (`gen_design` split-plot, 33 runs in 11 plots of 3, η = 1): equal dense GLS log-determinant 13.5136, Δ = 0 (#220, [report](reports/w8-skpr/summary.md)); no wider skpr or JMP parity is claimed.
- Real PyPI publication requires the Scientist.

## [0.6.0] — 2026-11-06

### Added
- D/A/I one-/two-swap VND with criterion-specific floors (#92, #108; [API](docs/MILESTONE_API_HISTORY.md)).
- Fixed-run augmentation (#98; [API](docs/MILESTONE_API_HISTORY.md)) and candidate constraints/effects coding (#94; [API](docs/MILESTONE_API_HISTORY.md)).
- Typed public API and shipped `py.typed` (#100).
- Public documentation site with executed examples (#104; [quick start](https://johnnyzpiggy.github.io/TorchOED/)).
- macOS and minimum-torch CI (#96), sdist checks and TestPyPI publishing workflow (#106).

### Changed
- Approximate-design dual floors (#115, gate 4b): D median 0.9316 over eight dev cases; grid3 n=20 A/I 0.9395/0.9579 ([evidence](reports/w113/summary.md)).
- Trusted internal D verification (#117): outputs bit-identical, head/base time 0.81-0.96; 5/8 dev cases meet <=3x fastest PyDOE exchange ([evidence](reports/w114/summary.md)).

### Known limitations
- CPU float64 numerical certificates are not global optimality proofs; experimental API, no GPU support claim.
- P1 time target remains unmet on grid2 n=6/n=7 and grid3 n=10; ten TorchOED restarts are compared with single PyDOE calls.
- H5-H8 are frozen; week-end held-out evaluation is pending. Real PyPI publication requires the Scientist.

## [0.5.0] — 2026-10-31

### Added
- Certified `d_efficiency_lower_bound` on search results and comparable benchmark designs.
- Fixed CPU comparisons with PyDOE 1.6.0 and a consolidated [Beta report](reports/beta/summary.md).

### Changed
- `k2_exchange` ranks two-swaps using G-based scores, exact verification of survivors, prefix pruning, and closed-form survivor scores (B1–B6).
- The fixed random500 n=20 case takes 1.331 s (3.13× sequential; the ≤3× target is not met); G2 scale results are recorded in the Beta report.

### Known limitations
- CPU float64 only for M3 search; numerical local certificates and efficiency floors do not establish global optimality. No GPU or PyDOE parity claim.
- Experimental API; compatibility is not guaranteed.

## [0.1.0] — 2026-10-31

### Added

#### M1 — constructors and features
- `full_factorial`: enumerate factorial level indices ([API](docs/MILESTONE_API_HISTORY.md)).
- `ff2n`: construct signed two-level factorial corners ([API](docs/MILESTONE_API_HISTORY.md)).
- `lhs`: generate Latin hypercube samples ([API](docs/MILESTONE_API_HISTORY.md)).
- `sobol`: generate Sobol sequence samples ([API](docs/MILESTONE_API_HISTORY.md)).
- `polynomial_features`: expand factors into a polynomial model matrix ([API](docs/MILESTONE_API_HISTORY.md)).

#### M2 — information and criteria
- `exact_information`: form the information matrix for exact observation IDs ([API](docs/MILESTONE_API_HISTORY.md)).
- `weighted_information`: form probability-weighted information ([API](docs/MILESTONE_API_HISTORY.md)).
- `d_optimality`: score numerical SPD information by log determinant ([API](docs/MILESTONE_API_HISTORY.md)).
- `a_optimality`: score numerical SPD information by negative inverse trace ([API](docs/MILESTONE_API_HISTORY.md)).
- `e_optimality`: score numerical PSD information by its minimum eigenvalue ([API](docs/MILESTONE_API_HISTORY.md)).
- `c_optimality`: score a contrast by negative variance on SPD information ([API](docs/MILESTONE_API_HISTORY.md)).

#### M3 — search and scoring
- `fedorov_exchange`: improve provided IDs with deterministic one-swaps ([API](docs/MILESTONE_API_HISTORY.md)).
- `score_two_swaps`: score and verify every legal simultaneous two-swap ([API](docs/MILESTONE_API_HISTORY.md)).
- `k2_exchange`: run deterministic one-/two-swap VND from provided IDs ([API](docs/MILESTONE_API_HISTORY.md)).
- `d_optimal_design`: select the best seeded feasible-start VND restart ([API](docs/MILESTONE_API_HISTORY.md)).

### Known limitations
- M3 search and scoring require CPU float64 inputs.
- Local-optimality certificates are numerical, not exact or global.
- No GPU support claim.
- No PyDOE parity claim.
- Experimental API; compatibility is not guaranteed.
