# P4 gate — grid-free continuous designs

Gate text for P4 work. Each section records verified mathematics: the Mathematician's answer, the Architect's independent verification, and the exact oracles that code must reproduce. Numbering continues from `P3_GATE.md`.

## §166 — Box certificate for continuous D/A/I designs by Bernstein enclosure (PROVED; [Math] #870)

Setting. X = [−1, 1]^k. f(x) ∈ ℝ^p is the full polynomial of total degree ≤ q (columns of `polynomial_features(x, q)` for q = 2). A design ξ = {(x_r, w_r)} has M = Σ_r w_r f(x_r) f(x_r)ᵀ ≻ 0. B is fixed PSD with C = tr(B M⁻¹) > 0 (A: B = I; I: B = the region moment matrix). Q = M⁻¹ (D) or Q = M⁻¹ B M⁻¹ (A/I). P(x) = f(x)ᵀ Q f(x) is a polynomial of total degree ≤ 2q; P = d (D) or s (A/I).

Theorem (efficiency bounds over all designs on X). If U ≥ max_{x∈X} P(x), then
- D: the D-efficiency of ξ relative to the best design on X, exp((log det M − sup_ν log det M_ν)/p), is ≥ p/U;
- A/I: C*/C ≥ C/U, where C* is the infimum of tr(B M_ν⁻¹) over all designs ν on X.
Proof. D: for any probability measure ν on X, eigenvalue AM–GM gives det(M_ν)/det(M) ≤ (tr(M⁻¹M_ν)/p)^p and tr(M⁻¹M_ν) = ∫ d dν ≤ U; singular M_ν has determinant 0. A/I: tr(B N⁻¹) is convex on SPD N with gradient −N⁻¹BN⁻¹; its tangent at tM (t > 0) gives C_ν ≥ 2C/t − ∫P dν / t² ≥ 2C/t − U/t²; t = U/C gives C_ν ≥ C²/U; limits of SPD competitors with finite cost obey the same bound. No candidate grid is assumed. At an optimal design U = max P = p (D) or C (A/I), so the bound equals 1.

Enclosure (PROVED). Coordinate degree n = 2q. Map x = −1 + 2z, z ∈ [0, 1]^k, and write P = Σ_α c_α z^α (α_l ≤ n). Tensor Bernstein coefficients: b_j = Σ_{α≤j} c_α ∏_l binom(j_l, α_l)/binom(n, α_l), 0 ≤ j_l ≤ n. Bernstein basis functions are nonnegative and sum to 1, so max_j b_j ≥ max P on the box. Midpoint subdivision along each axis by de Casteljau (left child j ↦ Σ_{i≤j} binom(j, i) b_i / 2^j, right child j ↦ Σ_{i≥j} binom(n−j, i−j) b_i / 2^{n−j}) makes every child coefficient a convex combination of parent coefficients, so U_L = max over all leaf coefficients after L levels is nonincreasing in L and U_L ≥ max_X P. With side h = 2·2^{−L}, |b_j − P(a)| ≤ Σ_{α≠0} sup_X|∂^α P| h^{|α|}/α! for the leaf anchor a, so U_L ↓ max_X P (O(h); no sharp rate claimed).

Linear algebra form (for code). Every step is a per-axis linear map on an (n+1)^k coefficient tensor: power coefficients in x → in z (binomial matrix of x = 2z − 1), power → Bernstein (matrix A_{jα} = binom(j, α)/binom(n, α) for α ≤ j), L subdivision levels (stacked left/right de Casteljau matrices, giving a (2^L (n+1)) × (n+1) matrix per axis). U_L is the maximum entry of the tensor after applying the composed matrix along each of the k axes. Memory (2^L (n+1))^k entries; cost O(k (2^L (n+1))^k (n+1)) after the O(p²) accumulation of Q_ab into exponent α_a + α_b and the O(p³) inverse.

Arithmetic. Rational Q and rational boxes give an exact certificate. Float64 evaluation without outward rounding is NOT a rigorous enclosure; float64 values are reported as float64 bounds, not interval certificates (same convention as `distinct_d_efficiency_bound`).

Gradients (PROVED). With J_r = ∂f(x_r)/∂x_r (p × k): ∂ log det M/∂x_r = 2 w_r J_rᵀ M⁻¹ f(x_r); ∂ tr(B M⁻¹)/∂x_r = −2 w_r J_rᵀ M⁻¹ B M⁻¹ f(x_r); weight derivatives d(x_r) and −s(x_r). A pairwise weight step with fixed support keeps the §150 line contract. Coordinate moves do NOT keep the affine line formula or concavity; they keep monotone accepted objective values only with feasible projected directions, actual-objective backtracking and rejection of singular trials. Alternating accepted coordinate and weight steps is monotone, not a global convergence proof; the box certificate is independent of the optimizer.

Exact oracles (unscaled monomials; A uses B = I).
- k = 1, f = (1, x, x²), weights 1/3 at −1, 0, 1 (D-optimal): det M = 4/27, d(−1) = d(0) = d(1) = 3 = max, β = 1.
- k = 1, weights 1/4, 1/2, 1/4 at −1, 0, 1 (A-optimal): C = 8, s = 8 at the support = max, β = 1. Same design under D: det M = 1/8, d(0) = 2, d(±1) = 4 = max, β = 3/4 ≤ true D-efficiency (27/32)^{1/3}.
- k = 2 full quadratic (D-optimal on the whole square): u = (105 + 5√57)/192, v = (405 + 65√57)/1536; weight v/4 at each corner, (u − v)/2 at each of (±1, 0), (0, ±1), 1 − 2u + v at the origin (≈ 0.14579, 0.08016, 0.09619); det M = u²v(u − v)(u + v − 2u²) ≈ 0.0114269987; max d = 6 at all nine support points, β = 1.
- Observed float64 enclosure (Architect, NumPy reference of the linear-algebra form): for all four oracles U_0 = 9, 34.6667, 6.6667, 20.3468 and U_L equals the exact maximum (3, 8, 4, 6) to 1e-12 for every L ≥ 1.

Verification. Mathematician: SymPy stationarity and Fraction Bernstein/dense-grid checks for k = 1, 2, 3 (#870). Architect (2026-12-04, fresh verifier): Bernstein identity exact in Fraction (k = 1, 2); enclosures for random rational designs with random rational support (k = 1 to depth 6 vs 20001 points, k = 2 to depth 4 vs 201²) all ≥ grid max and nonincreasing, de Casteljau leaves equal to direct leaf coefficients exactly; efficiency bounds on 200 random 1D designs; 1D oracles exact; 2D oracle max d = 6.000000000000001 on 401², no logdet increase under 2000 weight perturbations; gradients vs central differences (rel. 4.9e-9). PASS.

## §167 — MNL discrete choice information, D/DB-error, gradient and exchange update (PROVED; [Math] #992)

Setting. S choice sets, set s has J alternatives with attribute rows x_{sj} ∈ ℝ^p (X_s ∈ ℝ^{J×p}, coding fixed by the design). β ∈ ℝ^p. p_s = softmax(X_s β) (evaluate with a stable logsumexp). One independent categorical response per set.

Information (PROVED). H_s = X_sᵀ (diag(p_s) − p_s p_sᵀ) X_s = Σ_j p_{sj} z_{sj} z_{sj}ᵀ with z_{sj} = x_{sj} − μ_s, μ_s = Σ_j p_{sj} x_{sj}; M(X, β) = Σ_s H_s (no division by S; a replicated set multiplies its term). A column constant within a set cancels. A no-choice alternative is an all-zero generic row plus its own alternative-specific constant (ASC) column; ASCs are identified relative to a reference alternative.

Identifiability (PROVED). vᵀ M v = Σ_s Var_{p_s}(vᵀ x_{sj}); for finite β, M ≻ 0 iff the within-set contrasts x_{sj} − x_{s1} span ℝ^p (independent of β in exact arithmetic). S(J − 1) ≥ p is necessary, not sufficient. Code returns a singular status and criterion +∞ for a nonidentifiable design (no pseudo-determinant, no silent regularization).

Criteria (PROVED contract). D-error = exp(−log det M / p). DB-error over equally weighted prior draws β_1..β_R = (1/R) Σ_r D-error(β_r) (mean of D-errors, NOT exp(−mean log det / p)); an infinite draw makes DB-error +∞ (draws are not dropped). A-error = tr(M⁻¹) (unnormalized; any 1/p scaling is stated explicitly). idefix conventions (A-error normalization, handling of non-finite draws, D(B)-error reported without the no-choice row) are NOT_VERIFIED and are settled only by `r-oracle.yml` runs.

Gradient (PROVED). With G = M⁻¹, h_{sj} = z_{sj}ᵀ G z_{sj}, h̄_s = Σ_i p_{si} h_{si}:
∂ log det M / ∂ x_{sj} = p_{sj} [ 2 G z_{sj} + (h_{sj} − h̄_s) β ].
Probabilities change with x_{sj}; freezing them gives a wrong derivative. For one draw, ∂ D-error = −(D-error / p) ∂ log det M; DB averages draw gradients.

Exchange update (PROVED). L_s = [√p_{sj} z_{sj}]_j (p × J), so H_s = L_s L_sᵀ. After changing set s (all of its probabilities change; recompute the softmax, never only the replaced row), let L'_s be the new factor, U = [L'_s, L_s], C = diag(I_J, −I_J). Then M' = M + U C Uᵀ, det M' / det M = det(I_{2J} + C Uᵀ G U), and if M' ≻ 0, G' = G − G U (C + Uᵀ G U)⁻¹ Uᵀ G. Cost O(p²J + pJ² + J³). No stability guarantee for repeated inverse updates: refresh G by Cholesky periodically and reject trials whose M' is not positive definite.

Exact oracles (effects coding, p = 2, J = 2, S = 2, X_1 = [(1, 1), (−1, 1)], X_2 = [(1, 1), (1, −1)]).
- β = (0, 0): M = I₂, det M = 1, D-error = 1.
- β = (1/2, −1/2): M = 4e/(1 + e)² I₂ = 0.7864477329659274 I₂, det M = 16e²/(1 + e)⁴ = 0.6185000366872466, D-error = (1 + e)²/(4e) = 1.2715403174076219.
- Exchange at β = 0: replacing row 2 of X_1 by (−1, −1) gives H'_1 = [[1, 1], [1, 1]], M' = [[1, 1], [1, 2]], det M' / det M = 1, M'⁻¹ = [[2, −1], [−1, 1]]; before the exchange the gradient for row 1 of X_1 is (1, 0).
- idefix reference value: NOT_RUN; to be frozen from the documented `CEA` example via `r-oracle.yml` (lvls (3, 3, 3), dummy coding, alt.cte (0, 1), n.alts 2, n.sets 8, mu (1.2, 0.8, 0.2, −0.3, −1.2, 1.6, 2.2), Sigma I₇, set.seed(123), 10 MASS::mvrnorm draws).

Verification. Architect (2026-12-04, float64): gradient vs fourth-order central differences on 200 random designs (p 2–5, J 2–4), max relative error 1.6e-9; signed rank update determinant ratio and Woodbury inverse vs direct recomputation, max relative error 2.1e-11; all four fixtures reproduced. idefix source/documentation claims in #992 not spot-checked (web unreachable from the Architect run) and not used as gate facts. PASS for the mathematics above.

## §168 — Grid-free vertex-direction optimizer with Bernstein point selection and certified stopping (PROVED; [Math] #1002)

Setting. As §166: X = [−1, 1]^k, full quadratic f ∈ ℝ^p, design ξ with M ≻ 0, B ≻ 0 fixed for A (B = I) and I (region moments), C = tr(B M⁻¹), P = d (D) or s (A/I), threshold τ = p (D) or C (A/I). For a point x⁺ write v = f(x⁺), d = vᵀM⁻¹v, h = vᵀM⁻¹BM⁻¹v, and M_α = (1 − α)M + α v vᵀ.

Vertex step and exact line search (PROVED). det M_α = det M (1 − α)^{p−1} (1 + α(d − 1)) for 0 ≤ α < 1; the derivative of log det at α = 0 is d − p. If d > p (p > 1) the unique maximizer is α = (d − p)/(p(d − 1)); otherwise α = 0. For A/I, with t = α/(1 − α): C_α = (1 + t)[C − t h/(1 + t d)]; the derivative at α = 0 is C − h. If h ≤ C take α = 0; otherwise t is the positive root of (C d² − h d) t² + 2(C d − h) t + (C − h) = 0 and α = t/(1 + t). For B ≻ 0 and p > 1, C d > h (h/d ≤ λ_max(M^{−1/2} B M^{−1/2}) < C), so the root is finite and unique (C_α is strictly convex in α). A positive gap P(x⁺) − τ gives a strict improvement.

Point selection (PROVED). At Bernstein depth L (§166 enclosure) take a leaf box whose coefficient attains U_L and evaluate P at candidate points in that leaf (its centre, optionally the Greville point of the maximizing coefficient), keeping the largest actual P. U_L − P(x⁺) → 0 as L → ∞ (Lipschitz bound on boxes of diameter O(2^{−L})). A local maximum is never used as an upper bound.

Convergence (PROVED for D and for A/I with B ≻ 0). Monotone iterates stay in a uniformly SPD set (λ_min ≥ det M₀ / R^{p−1} for D, ≥ λ_min(B)/C₀ for A/I, R = max_X ‖f‖²). With g = max_X P − τ ≥ 0, concavity gives F* − F ≤ g (F = log det M, resp. −C). If the oracle error U_L − P(x⁺) ≤ ε_n → 0, the criterion values converge to the optimum over all designs on X. Weight re-optimization on the current support, coordinate moves of support points, dropping zero weights and merging points may be interleaved ONLY when the actual criterion does not worsen and M stays SPD; unconditional fixed-tolerance merging is not covered. For singular B the uniform-SPD step fails (M = diag(1, ε), B = diag(1, 0) keeps C = 1); convergence for singular B is CONJECTURE and not used.

Stopping and certificate (PROVED). At every iterate the §166 bound β = τ/U_L (D: p/U_L; A/I: C/U_L) is a valid lower bound on efficiency over all designs on X, independent of the history. Stop when β ≥ 1 − tol; when no improving point is found at depth L, increase L; at an iteration or depth cap return the current design with its own freshly computed U_L and β, labelled as not having reached the target. Float64 values are float64 bounds, not interval certificates (§166 convention).

Exact oracles (unscaled monomials).
- k = 1, weights 1/3 at −1/2, 0, 1/2: det M = 1/432; d(0) = 3, d(±1) = 57 = max over [−1, 1]; vertex step at x⁺ = ±1: α = 9/28, det M_α = 6859/338688.
- k = 2, uniform 1/9 on {−1, 0, 1}²: det M = 64/6561; d(x, y) = 1 + (3/2)(x² + y²) + (9/2)[(x² − 2/3)² + (y² − 2/3)²] + (9/4)x²y²; d = 5 at the centre and the axis points, max d = 29/4 at the four corners; vertex step at a corner: α = 1/30, det M_α = (64/6561)(29/30)^5 (29/24), log det M_α = −4.610280984725084.
- Optima to be reached (§166): k = 1 D log det = log(4/27); k = 1 A C = 8 (weights 1/4, 1/2, 1/4 at −1, 0, 1); k = 2 D log det = log(u²v(u − v)(u + v − 2u²)) = −4.47177641934328.

Per-iteration cost. M and inverse O(sp² + p³); sensitivity coefficients O(p²); Bernstein tensor O(k (5·2^L)^k · 5) time and (5·2^L)^k memory; vertex update O(p²); weight re-optimization by `approximate_design` on the support (§150).

Verification. Architect (2026-12-04, fresh verifier, Fraction and float64): determinant identity rel. 1e-13 and D step maximizer vs 2·10⁵-point α grids; A/I closed form vs direct inversion rel. 7e-10, root vs grid minimizer, C − h/d > 0 and convexity on random SPD cases; additive bounds and β ≤ true efficiency on 2000 random k = 1 designs; both oracles exact in Fraction (k = 2 sensitivity polynomial identical on a 15 × 11 rational grid, corners the only maximizers on 401²); Bernstein gap → 0 on an interior maximum. Wynn (1970) reference not checked (identifier recalled); the proof is self-contained. PASS.

## §169 — GP information-gain batches as ridge D-augmentation; BoTorch/Ax adapter boundary (PROVED / OBSERVED; [Math] #995)

Setting. Finite candidates x_1..x_m; latent GP values f with (posterior) covariance K ∈ ℝ^{m×m}, K ⪰ 0, fixed hyperparameters; independent Gaussian noise σ² > 0. For a batch B of k candidates, the information gain is IG(B) = ½ log det(I_k + σ⁻² K_BB).

Finite-rank identity (PROVED). With prior θ ~ N(0, Σ), Σ ≻ 0, f = Φθ, run rows A (multiset) and H_A = Σ⁻¹ + σ⁻²Φ_AᵀΦ_A, the posterior latent covariance is K_{B|A} = Φ_B H_A⁻¹ Φ_Bᵀ (independent of the responses) and det(I_k + σ⁻²K_{B|A}) = det(H_A + σ⁻²Φ_BᵀΦ_B)/det(H_A) (Sylvester), for rank-deficient Φ_A and with repeated rows as repeated observations. Exact oracle: Σ = diag(2, 1), σ² = 1, Φ rows (1, 0), (0, 1), (1, 1), (1, −1), A = (0): ratio 7 for B = (2, 3) and 13/3 for B = (1, 2).

Ridge reduction (PROVED). For any factor K = LLᵀ (L ∈ ℝ^{m×r}, any r ≥ rank K, zero columns allowed) and F = L/σ: det(I_r + F_BᵀF_B) = det(I_k + σ⁻²K_BB). Hence maximizing IG over batches equals D-augmentation of the fixed ridge I_r by the rows F_B, with no other fixed runs (the run set is already in K; adding it again double counts). The ridge rows must be fixed and not selectable again: with p = 1, F = (1/2) and one selectable pseudo-row 1, choosing the pseudo-row gives det 2 > 5/4 for the real candidate. A common normalization by n scales the ridge and the data together (constant −r log n). For k = 1, F_i = √K_ii/σ (p = 1) orders candidates exactly by IG. An exchange search optimizes this objective heuristically; global optimality needs enumeration or a certificate.

Distinct-row batches (implementation property of `src/torchoed/d_optimal_design.py`, asserted by the adapter tests). The exact-design exchange draws distinct starting IDs and never repeats an ID, so batches built on it contain k distinct candidates and fixed pseudo-rows cannot be re-selected.

Exact batch oracle (Architect, Fraction enumeration over distinct batches, K = Φ diag(2/3, 1) Φᵀ from the oracle above): K = [[2/3, 0, 2/3, 2/3], [0, 1, 1, −1], [2/3, 1, 5/3, −1/3], [2/3, −1, −1/3, 5/3]], σ² = 1. k = 1: det 8/3 at 2 and 3 (tie); k = 2: unique maximum det 7 at (2, 3), next 13/3; k = 3: unique maximum det 28/3 at (1, 2, 3), next 9.

Landscape (OBSERVED by the Mathematician 2026-12-04; Architect spot-check 2026-12-05 of 6 claims PASS). ax-platform 1.3.1 (2026-06-09, MIT, Python ≥ 3.11, depends on botorch ≥ 0.18.1, < 0.18.2); botorch 0.18.1 (2026-06-08, MIT, Python ≥ 3.11; its PyPI page states both torch ≥ 2.4 and ≥ 2.0.1). `botorch.optim.optimize_acqf_discrete(acq_function, q, choices, max_batch_size=2048, unique=True, …)` returns (candidates, values) and for q > 1 conditions sequentially (greedy), not jointly. Ax `Client.attach_trial(parameters=…)` / `complete_trial(trial_index=…, raw_data=…)`; legacy `AxClient` deprecated. CONJECTURE (not used): `model.posterior(X, observation_noise=False).distribution.covariance_matrix` gives the latent joint covariance for a single-output model.

Adapter boundary. TorchOED takes a latent covariance K (from any GP library) and returns k distinct candidate IDs with their IG; GP fitting, hyperparameters, acquisition choice, Ax trial attachment/completion and outcome handling stay outside TorchOED and add no dependency.

Verification. Architect (2026-12-04/05, exact Fraction): finite-rank identity on 300 random cases with repeats and rank-deficient Φ_A, whitened and full-GP forms (#995, Q1 PASS); ridge identity det(I_r + F_BᵀF_B) = det(I_k + K_BB/σ²) and the n-normalization on 300 random cases with repeated rows, 0 mismatches; pseudo-row counterexample 2 vs 5/4; batch oracle by enumeration. PASS.

## §170 — Resolvable α-designs from generating arrays: construction, concurrences, DFT efficiency factors, A-efficiency bound (PROVED; [Math] #1012)

Notation. v = s·k treatments, block size k, s = v/k blocks per replicate, r replicates. Generating array α ∈ Z_s^{k×r}. Treatment (i, u), 0 ≤ i < k, u ∈ Z_s, has label i·s + u. Efficiency factors e_1..e_{v−1} are the nonzero eigenvalues of C/r with C = rI − NNᵀ/k (N the v × rs incidence); E_A = (v − 1)/Σ 1/e_i, and E_A = 0 for a disconnected design.

Construction (PROVED). For replicate j and shift t ∈ Z_s, block B[j, t] = {i·s + ((α[i, j] + t) mod s) : i = 0..k−1}. Each block has k distinct treatments (one per row group i); for fixed j each treatment (i, u) lies in exactly one block, t = u − α[i, j] mod s. Hence r replicates, rs blocks, each replicate a partition of the v treatments. Integer tensor form: labels[j, t, i] = i·s + (α[i, j] + t) mod s.

Concurrences (PROVED). (NNᵀ)[(i,u),(h,w)] = Σ_j 1{u − w ≡ α[i, j] − α[h, j] (mod s)}; the diagonal is r and distinct treatments in the same row group never concur. All off-diagonal concurrences are ≤ 1 (an α(0,1) design) iff for every i ≠ h the r differences α[i, j] − α[h, j] are distinct mod s (so r ≤ s).

DFT spectrum (PROVED). C is a k × k array of s × s circulant blocks. With ω = exp(2πi/s) and V_l[i, j] = ω^(−l·α[i, j]) (k × r), the efficiency spectrum is the union over l = 0..s−1 of the eigenvalues of E_l = I_k − V_l V_lᴴ/(r·k), with exactly one structural zero removed at l = 0 (E_0 = I − 11ᵀ/k has eigenvalues 1 (k−1 times) and 0). Any further zero means the design is disconnected and E_A = 0 (not a harmonic mean over the positive eigenvalues). Cost O(s·k²·r + s·k³); conjugate frequencies l and s − l have identical spectra.

Bound (PROVED). tr(C/r) = v − s = v(k−1)/k. For a connected design Cauchy–Schwarz gives (Σ e)(Σ 1/e) ≥ (v − 1)², hence E_A ≤ U = v(k−1)/(k(v−1)); a disconnected design has E_A = 0 ≤ U. Equality iff all v − 1 efficiency factors are equal (balanced concurrences). U is a universal bound for every resolvable (indeed every equireplicate proper) block design with these (v, k); it is not the sharper published α-design bound. E_A/U is a certified ratio.

Normalization and search (PROVED). Adding a constant to row i of α relabels treatments within group i; adding a constant to column j relabels the blocks of replicate j. Both preserve the spectrum, so the first row and first column may be fixed to 0, leaving s^((k−1)(r−1)) arrays; exhaustive enumeration of these finds the best array in the α-array family (not necessarily the best resolvable design). Strict-improvement single-entry exchange terminates at a single-entry local optimum only. No claim of matching published tables (John & Williams 1995, Table 4.x) is made.

Exact oracles (PROVED; Architect Fraction recomputation of construction → dense C → E_A and eigenvalue multiplicities, 2026-12-05).
| case | α rows (i = 0..k−1) | efficiency factors (multiplicity) | E_A | U |
|---|---|---|---|---|
| a: v = 6, k = 3, r = 2, s = 2 | (0,0), (0,0), (0,1) | 1 (3), 1/3 (1), 2/3 (1) | 2/3 | 4/5 |
| b: v = 12, k = 4, r = 3, s = 3 | (0,0,0), (0,0,1), (0,1,0), (0,2,2) | 1 (5), 1/2 (2), 3/4 (4) | 33/43 | 9/11 |
| c: v = 20, k = 4, r = 2, s = 5 | (0,0), (0,1), (0,2), (0,3) | 1 (11), 3/8 (4), 5/8 (4) | 285/421 | 15/19 |

Blocks by replicate (zero-based labels, t = 0..s−1):
a: [[0,2,4],[1,3,5]]; [[0,2,5],[1,3,4]].
b: [[0,3,6,9],[1,4,7,10],[2,5,8,11]]; [[0,3,7,11],[1,4,8,9],[2,5,6,10]]; [[0,4,6,11],[1,5,7,9],[2,3,8,10]].
c: [[0,5,10,15],[1,6,11,16],[2,7,12,17],[3,8,13,18],[4,9,14,19]]; [[0,6,12,18],[1,7,13,19],[2,8,14,15],[3,9,10,16],[4,5,11,17]].
Case (a): over all 2⁶ = 64 arrays the maximum E_A is 2/3 ≤ U = 4/5. Case (c) is α(0,1); (a) and (b) are not.

Reference: Patterson, H. D. and Williams, E. R. (1976), A new class of resolvable incomplete block designs, Biometrika 63(1), 83–92, doi:10.1093/biomet/63.1.83. John, J. A. and Williams, E. R. (1995), Cyclic and Computer Generated Designs, 2nd ed., Chapman & Hall.

## §171 — MaxDiff (best–worst) choice information: sequential and paired models, identifiability, gradient and exchange update (PROVED; [Math] #1093)

Setting. §167 notation: S sets, X_s ∈ ℝ^{J×p} with J ≥ 3, β ∈ ℝ^p, u_{sj} = x_{sj}ᵀβ. One best–worst response (b, w), b ≠ w, per set; responses are independent across sets. For a softmax block with rows z_i and probabilities q_i ∝ exp(ε z_iᵀβ), ε = ±1, write m = Σ_i q_i z_i and Cov_q(z) = Σ_i q_i (z_i − m)(z_i − m)ᵀ; §167 is H_s = Cov_{p_s}(x_s).

Sequential model (PROVED). P(b, w | s) = p_{sb} q^{(b)}_{sw} with p_s = softmax(X_s β) and q^{(b)}_s = softmax(−X_{s,−b} β) over the J − 1 rows other than b (best first, then worst among the rest). The score is (x_{sb} − μ_s) − (x_{sw} − μ_{sb}), μ_{sb} = Σ_{j≠b} q^{(b)}_{sj} x_{sj}; the second part has conditional mean zero given b, so the cross term vanishes and
H_s^{seq} = H_s + Σ_b p_{sb} H_{s,b},  H_{s,b} = Cov_{q^{(b)}_s}(x_{s,−b}).
In particular H_s^{seq} ⪰ H_s: a best–worst response is at least as informative as a best-only response. Factor: L_s^{seq} has the J columns √p_{sj} (x_{sj} − μ_s), then for each b = 1..J the J − 1 columns √(p_{sb} q^{(b)}_{sj}) (x_{sj} − μ_{sb}), j ≠ b; size p × J², H_s^{seq} = L_s^{seq} L_s^{seqᵀ}, rank ≤ min(p, J − 1).

Paired model (PROVED). P(b, w | s) = exp(u_{sb} − u_{sw}) / Σ_{i≠j} exp(u_{si} − u_{sj}). It is the §167 MNL over the J(J − 1) ordered difference rows y_{s,bw} = x_{sb} − x_{sw} (order: b outer, w inner, w ≠ b): π_s = softmax(Y_s β), H_s^{pair} = Cov_{π_s}(y_s), factor L_s^{pair} = [√π_{s,bw} (y_{s,bw} − m(π_s))] of size p × J(J − 1), rank ≤ min(p, J − 1).

Identifiability (PROVED). For finite β, M^{seq} = Σ_s H_s^{seq} ≻ 0 and M^{pair} = Σ_s H_s^{pair} ≻ 0 each hold iff the within-set contrasts x_{sj} − x_{s1} span ℝ^p — the same condition as best-only §167. A nonidentifiable design gets criterion +∞, as in §167.

Criteria. D-, DB- and A-error exactly as §167, with M replaced by M^{seq} or M^{pair}.

Gradient (PROVED). G = M⁻¹. For a softmax block (z, q, ε) let T = tr(G Cov_q(z)) and, for row i, Γ_i(q, ε) = 2 q_i G (z_i − m) + ε q_i [(z_i − m)ᵀ G (z_i − m) − T] β (with ε = +1 and z = x_s this is the §167 term). Sequential, row j of set s, with T_b = tr(G H_{s,b}):
∂ log det M^{seq} / ∂ x_{sj} = Γ_j(p_s, +1) + Σ_{b≠j} p_{sb} Γ_j(q^{(b)}_s, −1) + p_{sj} [T_j − Σ_b p_{sb} T_b] β,
where Γ_j(q^{(b)}_s, −1) is taken in the block of the J − 1 rows other than b. The last term differentiates the best-choice probabilities that weight the conditional blocks; omitting it or freezing any probability gives a wrong derivative. Paired: ∂ log det M^{pair} / ∂ x_{sj} = Σ_{w≠j} Γ_{(j,w)}(π_s, +1) − Σ_{b≠j} Γ_{(b,j)}(π_s, +1) with z = y_s. For one draw, ∂ D-error = −(D-error / p) ∂ log det M; DB averages draw gradients.

Exchange update (PROVED). As §167 with L_s replaced by L_s^{seq} (or L_s^{pair}): after changing set s, U = [L'_s, L_s], C = diag(I, −I) of total width 2J² (paired 2J(J − 1)), det M' / det M = det(I + C Uᵀ G U), and if M' ≻ 0, G' = G − G U (C + Uᵀ G U)⁻¹ Uᵀ G. rank(M' − M) ≤ min(p, 2(J − 1)); a thin rank factor is optional. The §167 stability caveats apply.

Exact oracles (effects coding, p = 2, J = 3, S = 1, X_1 = [(1, 0), (0, 1), (−1, −1)]).
- β = (0, 0): H_1 = [[2/3, 1/3], [1/3, 2/3]], H_1^{seq} = [[7/6, 7/12], [7/12, 7/6]], H_1^{pair} = [[2, 1], [1, 2]].
- β = (1/2, −1/2): with a = (√e, 1/√e, 1), Z = Σ_i a_i, D_{ij} = (x_i − x_j)(x_i − x_j)ᵀ: H_1 = Σ_{i<j} a_i a_j D_{ij} / Z²; H_1^{seq} = H_1 + Σ_b (a_b / Z) a_i a_j D_{ij} / (a_i + a_j)² with {i, j} the complement of b; H_1^{pair} = Σ_{i≠j} r_{ij} D_{ij} / R − v vᵀ / R² with r_{ij} = a_i / a_j, R = Σ_{i≠j} r_{ij}, v = Σ_{i≠j} r_{ij} (x_i − x_j). Numerically (symmetric):
  H_1 = [[0.773961962706678, 0.331283834829879], [0.331283834829879, 0.478909529278696]];
  H_1^{seq} = [[1.12853217825420, 0.596508535224317], [0.596508535224317, 1.05919376110451]];
  H_1^{pair} = [[1.69117939849708, 0.980686087891214], [0.980686087891214, 1.69117939849708]].
- External conventions (idefix, support.BWS, bwsTools): NOT_VERIFIED; no package value is used as a gate fact.

Verification. Architect (2026-12-05): direct enumeration of all (b, w) outcomes as Σ P(b, w) g gᵀ with the score g, 300 random float64 cases (p 1–3, J 3–4, |β| up to ~6), max error 1.3e-15 against both closed forms and L Lᵀ; exact Fraction enumeration at β = 0 equals the closed forms on 30 random rational cases and the hand oracle; rank(H^{seq}) ≤ min(p, J − 1) and H^{seq} − H ⪰ 0 on 200 cases; both gradients vs central differences on 50 designs (p 2–3, J 3–4, S up to 6), max relative error 8.3e-10; exchange determinant ratio and Woodbury inverse vs direct recomputation on 50 cases, max relative error 1.5e-15, rank(M' − M) ≤ min(p, 2(J − 1)); the closed forms at β = (1/2, −1/2) reproduce the numbers above. PASS.

## §173 — Bernstein enclosures on the simplex and the unit ball; symmetric shortcuts; ball and simplex D-optimal oracles (PROVED; [Math] #1039)

Setting. As §166: a design ξ with M ≻ 0, Q = M⁻¹ (D) or M⁻¹ B M⁻¹ (A/I), P(x) = f(x)ᵀ Q f(x), threshold τ = p (D) or C = tr(B M⁻¹) (A/I). The §166 theorem holds for any compact region X: if U ≥ max_X P, then D-efficiency ≥ p/U and C*/C ≥ C/U over all designs on X. This section gives U for X = the standard simplex and X = the closed unit ball.

Simplex enclosure (PROVED). X = {x ∈ ℝ^k : x_i ≥ 0, Σ x_i ≤ 1}, barycentric λ_0 = 1 − Σ x_i, λ_i = x_i. For P(x) = Σ_{|α|≤n} a_α x^α the degree-n Bernstein coefficients, β ∈ ℕ₀^{k+1}, |β| = n, are
b_β = Σ_α a_α ∏_{i=1}^k (β_i)_{α_i} / (n)_{|α|},
with falling factorials (r)_s = r(r−1)…(r−s+1), (r)_0 = 1 ((β_i)_{α_i} = 0 if α_i > β_i). Bernstein basis functions are nonnegative and sum to 1, so min b ≤ P ≤ max b on X. A child simplex with vertices v_0..v_k is handled by substituting x = v_0 + Σ_i y_i (v_i − v_0) and applying the same conversion; there are D = binom(k + n, n) coefficients.
Mesh: with y_i = x_1 + … + x_i the simplex is 0 ≤ y_1 ≤ … ≤ y_k ≤ 1. Split the y-cube into dyadic cells of side 2^{−L}, triangulate each cell by the k! Kuhn simplices, keep those inside the ordered region: exactly 2^{kL} simplices that partition X, each of diameter ≤ 2√k·2^{−L} in x. U_L = max of all child coefficients satisfies 0 ≤ U_L − max_X P ≤ K h² = O(4^{−L}); P at the control point z_β = Σ_j β_j v_j / n attaining U_L is a feasible lower bound within the same gap. Cost O(2^{kL} D²) with precomputed maps.

Ball enclosure (PROVED). X = {‖x‖ ≤ 1}. Use the §166 dyadic boxes of [−1, 1]^k (side s = 2^{1−L}, tensor degree n per axis). For a box ∏[a_j, b_j] let d_j = 0 if a_j ≤ 0 ≤ b_j, else min(|a_j|, |b_j|); the box meets the ball iff Σ d_j² ≤ 1 (exact minimum squared norm on the box); discard a box iff Σ d_j² > 1. U_L = max of the coefficients of the retained boxes is ≥ max_ball P (boundary-straddling boxes are kept whole), nonincreasing in L when the retained leaves are children of retained parents, and 0 ≤ U_L − max_ball P ≤ G√k s + K′ s² = O(2^{−L}) with G = max over the cube of ‖∇P‖. The radially projected control point z / max(1, ‖z‖) of the largest coefficient is a feasible near-maximizer with the same gap bound. No spherical parametrization or SDP is needed.

Arithmetic. Exact-arithmetic results. Float64 coefficients and float64 box-discard tests are float64 bounds, not interval certificates (§166 convention); a rigorous version needs outward rounding and a certified lower bound on Σ d_j² (dyadic endpoints allow exact tests).

Symmetric shortcuts.
- Ball (PROVED). If M and B are invariant under signed coordinate permutations (D and A automatically in the `polynomial_features` basis), then for the full quadratic P = a + b t + c t² + d Σ x_i⁴ with t = ‖x‖², and P(√t u) is convex in t for each unit u. Hence max_ball P = max(P(0), P(e_1), P(1/√k, …, 1/√k)) (three evaluations). The centre can strictly dominate (oracle q = 9/10 below). Not valid for noninvariant B.
- Simplex (PROVED counterexample). A vertex / edge-midpoint shortcut is false for I-type B: for invariant SPD M, B = M c cᵀ M with c the coefficients of g(λ) = 1 − Σ λ_i² gives P = g², uniquely maximized at the barycentre (k + 1 ≥ 3). A D-only simplex shortcut is open and not used.

Exact oracles.
- Ball, k = 2, f = (1, x, y, x², y², xy) (`polynomial_features` order, p = 6). Mass 1 − q at the origin and q spread equally over the vertices of a regular polygon with ≥ 5 vertices on the unit circle (or uniformly on the circle; same M). det M = q⁵(1 − q)/256; P is radial: P(t) = (q − 2qt + t²)/(q(1 − q)) + 2t/q + 2t²/q, convex on [0, 1], P(0) = 1/(1 − q), P(1) = 5/q, max_ball P = max(1/(1 − q), 5/q).
  - q = 5/6: max P = 6 = p (globally D-optimal on the ball); det M* = 3125/11943936, log det M* = −8.24854469767739.
  - q = 1/2: det M = 1/16384, max P = 10, bound p/U ≤ 0.6 (true D-efficiency 0.785).
  - q = 9/10: P(0) = 10 > P(1) = 50/9 (centre dominates).
- Ball, general k, p = (k + 1)(k + 2)/2, centre mass 1 − q and a rotationally invariant shell of mass q: max_ball P = max(1/(1 − q), (p − 1)/q), minimized at q = (p − 1)/p with max P = p (globally D-optimal).
- Simplex, k = 2 (three components), Scheffé quadratic basis (λ_1, λ_2, λ_3, λ_1λ_2, λ_1λ_3, λ_2λ_3), p = 6. Weights 1/6 on the three vertices and three edge midpoints: max P = 6 at every node (globally D-optimal), det M* = 1/(4096·6⁶). Vertex weights 1/12 and midpoint weights 1/4: max P = 12, attained at the vertices.
- Architect float64 reference of the ball enclosure (tensor Bernstein degree 4 per axis, boxes discarded by the Σ d_j² test; NumPy, 2026-12-07) for the q = 5/6 design on a regular pentagon: U_0..U_6 = 33.7333…, 25.2, 25.2, 14.4375, 10.18359375, 7.734375, 6.863021850585941; for q = 1/2: U_4 = 16.111328125, U_6 = 11.383247375488285. These are reference values of the float64 algorithm, not mathematical constants.

Verification. Architect (2026-12-07, fresh verifier, Fraction and float64): simplex conversion formula exact in Fraction (k = 1..3, n = 2..4) and the tensor-axis ball conversion exact (k = 1, 2, n = 4); Kuhn kept-simplex count exactly 2^{kL} (k = 2, L ≤ 4; k = 3, L ≤ 3); simplex U_L never below the max over 4·10⁵ Dirichlet samples plus vertices and control points (worst −1.2e-14 float rounding at a vertex maximum), gap shrinking ≈ 4× per level; ball U_L minus sampled max always positive (k = 2, 3, 4; L ≤ 6/4/3), gap ≈ halving per level; three-point ball shortcut exact on 20 random invariant designs (D and A); simplex counterexample confirmed (P = 0, 0.25, 0.444 at vertex, edge midpoint, barycentre); ball oracles (det, radial P, max P = 6, 10, 10 at q = 5/6, 1/2, 9/10), general-k shell formula (k = 2, 3, 4), simplex identity S = 1 − 6e₂ + 24e₂² − 28e₃ ≤ 1 in Fraction and both simplex oracles reproduced. Gaps not fatal: the O(h²) constants K, K′ are argued, not stated; directed rounding is deferred. PASS.

## §182 — Ball enclosure with O(h²) boundary gap: Taylor bound with a separable quadratic dual (PROVED; [Math] #1228)
Setting (§173 notation): P(x) = f(x)ᵀ Q f(x) the sensitivity of a full quadratic model on the unit ball, k factors, boxes B = [l, u] of side h from a uniform 2^L tiling of [−1, 1]^k (h = 2·2^(−L)).

(a) Box bound. Let z = clip(0, l, u); discard B if ‖z‖² > 1. Let g = ∇P(z) and H ≥ sup_{‖x‖≤1} ‖∇²P(x)‖₂ (valid choice: Frobenius norm of the entrywise sums of absolute monomial coefficients of the Hessian entries, since |x^α| ≤ 1 on the ball; computed once). For t ≥ 0 let D(t) = t + Σ_i max_{l_i ≤ s ≤ u_i} (g_i s − t s²) (maximizer clip(g_i/(2t), l_i, u_i) for t > 0; for t = 0 the sign endpoint, z_i when g_i = 0). Then for every t ≥ 0
  U_B(t) = P(z) − g·z + D(t) + H k h²/2 ≥ max_{x ∈ B ∩ ball} P(x).
Proof: g·x ≤ D(t) for ‖x‖ ≤ 1; the segment [z, x] lies in the convex ball, ‖x − z‖² ≤ k h², Taylor.
(b) Choice of t. If the sign endpoint (t = 0 maximizer) is feasible use t = 0. If ‖z‖ = 1, B ∩ ball = {z}: use U_B = P(z). Otherwise bracket t by doubling from 1 until the clipped maximizer y(t) is feasible (‖y‖ ≤ 1), then bisect until t(1 − ‖y‖²) ≤ h² at the feasible endpoint. Then U_B − max_{B∩ball} P ≤ (H k + 1) h² (local O(h²) gap, also on tangential boxes). Arithmetic and comparisons only.
(c) Level bound. U^(L) = max over nonempty boxes of U_B, capped by all earlier levels' bounds (monotone). Gap ≤ 4(H k + 1)·4^(−L). Interior boxes may use the §173 Bernstein bound instead; the gap constant is then the larger of the two.
(d) Approximately symmetric designs (D). With S = sym-average of M over the signed-permutation group, s = λ_min(S) > ε ≥ ‖M − S‖₂ (M − S symmetric): P_M(x) ≤ P_S(x)/(1 − ε/s). For A/I with fixed PSD C: ‖M⁻¹CM⁻¹ − S⁻¹CS⁻¹‖₂ ≤ ‖C‖ ε/[s(s − ε)]·(1/(s − ε) + 1/s); multiply by sup_ball ‖f‖² ≤ 3 (unscaled full quadratic) for an additive bound. Not applicable if ε ≥ s.
(e) Oracle (k = 2): q on five equally weighted unit-circle vertices, 1 − q at the origin: P(r) = (1 − r²)²/(1 − q) + (2r² + 3r⁴)/q; max = max(1/(1 − q), 5/q): q = 5/6 → 6, q = 1/2 → 10. For P = a + b‖x‖² + c‖x‖⁴, H = max(|2b|, |2b + 4c|, |2b + 12c|). Taylor-only enclosure (all boxes, 80 bisections), L = 0..6: q = 5/6: 390, 102, 30, 12, 7.5, 6.375, 6.09375; q = 1/2: 386, 98, 31.3137…, 15.5923…, 11.4738…, 10.3684…, 10.0936… (gap ≈ ÷4 per level).
Scope: exact-arithmetic proofs; float64 implementations are bounds, not interval certificates (outward rounding not included). Architect verification PASS 2026-12-08 (independent float64/sympy checks: 360 random quartic box cases, 3000 dual cases, 40 symmetric-shortcut cases, oracle in exact rationals, table reproduced).
