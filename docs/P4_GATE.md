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
