# P5 gate — cuOED first-order solvers and GPU paths

Gate text for P5 work. Each section records verified mathematics: the Mathematician's answer, the Architect's independent verification, and the exact oracles that code must reproduce. Numbering continues from `P4_GATE.md`.

## §172 — Away-step Frank–Wolfe for D/A/I approximate designs: exact steps, gap and certificate, rank-one inverse (PROVED; [Math] #1061)

Setting (P3_GATE §149–§152). Candidates f_1, …, f_m ∈ ℝ^p, weights w on the simplex Δ_m, M = Σ_i w_i f_i f_iᵀ ≻ 0, p ≥ 2. Φ_D = log det M, Φ_A = −tr M⁻¹, Φ_I = −tr(B M⁻¹) with B ⪰ 0, B ≠ 0 (A is B = I). d_i = f_iᵀ M⁻¹ f_i, h_i = f_iᵀ M⁻¹ B M⁻¹ f_i, C = tr(B M⁻¹). Then ∂Φ_D/∂w_i = d_i, ∂Φ_{A/I}/∂w_i = h_i, Σ_i w_i d_i = p and Σ_i w_i h_i = C. Write s = d, τ = p (D) or s = h, τ = C (A/I).

Gap and certificate (PROVED). The Frank–Wolfe gap is g(w) = max_j ∇Φ·(e_j − w) = max_i s_i − τ, and concavity gives Φ* − Φ(w) ≤ g(w). The committed efficiency bounds are exactly τ/(τ + g): D-efficiency ≥ p/max_i d_i (det M*/det M ≤ (max_i d_i/p)^p by eigenvalue AM–GM), and A/I C*/C ≥ C/max_i h_i (C² ≤ C* · max_i h_i by matrix Cauchy–Schwarz). Stopping when the bound is ≥ 1 − tol is the same rule as `approximate_design`.

Directions. One signed step t along w(t) = (1 − t) w + t e_k. Toward vertex j: k = j, t ∈ [0, 1]. Away from a support vertex l with w_l < 1: k = l, t ∈ [−w_l/(1 − w_l), 0]; t = −w_l/(1 − w_l) sets w_l = 0 (drop step). Wolfe–Atwood with away steps: j = argmax_i s_i, l = argmin over the support of s_i; take the toward direction if s_j − τ ≥ τ − s_l (or the support has one point), else the away direction.

Line identities (PROVED). With f = f_k, d = d_k, h = h_k, a = 1 − t, q = 1 + (d − 1) t (a, q > 0 on the SPD part of the interval):
M(t) = a M + t f fᵀ, det M(t) = det M · a^{p−1} q, M(t)⁻¹ = a⁻¹ [M⁻¹ − (t/q) M⁻¹ f fᵀ M⁻¹].

Exact D step (PROVED). If d > 1: t* = (d − p)/(p (d − 1)), clipped to the interval. If d ≤ 1: Φ_D is nonincreasing in t; take the left end point. The clipped t* never reaches a singular end point (toward: t* < 1/p; away: t* > −1/(d − 1)).

Exact A/I step (PROVED). For d > 0 put U = C − h/d ≥ 0 and V = h/d ≥ 0; then C(t) = tr(B M(t)⁻¹) = (C − t h/q)/a = U/a + V/q, convex on the SPD interval, with dC/dt = U/a² − V (d − 1)/q². If d > 1 and U, V > 0: R = √(U/(V (d − 1))) and t* = (1 − R)/(1 + R (d − 1)) (the root with a, q > 0), clipped to the interval. If d ≤ 1: C(t) is nondecreasing; take the left end point. If U = 0 or V = 0: use the sign of dC/dt. If d = 0 then h = 0 and C(t) = C/a. If a chosen A/I end point has q ≤ 0 (possible only for a drop step with h_l = 0 and d_l w_l = 1), take the toward direction instead.

Positive gap moves (PROVED from the above). If the chosen direction has a positive gap, t* ≠ 0: toward s_j > τ gives t* > 0; away τ > s_l gives t* < 0.

Exact hand cases (oracles). f(x) = (1, x, x²) at x ∈ {−1, 0, 1}, w = (1/2, 1/4, 1/4): det M = 1/8, C = tr M⁻¹ = 11, d = (2, 4, 4), h = (2, 32, 8).
- D toward e_3: t* = 1/9, w = (4/9, 2/9, 1/3), det M = 32/243.
- D away from e_1: t* = −1/3, w = (1/3, 1/3, 1/3), det M = 4/27.
- A toward e_3: dC/dt(0) = 3 > 0, t* = 0, tr M⁻¹ = 11.
- A away from e_1: U = 10, V = 1, R = √10, t* = −(√10 − 1)/(√10 + 1), tr M⁻¹ = (√10 + 1)²/2, det M = (1 + t*)(1 − t*)²/8.
Optimal designs on these three points: D (1/3, 1/3, 1/3); A (1/4, 1/2, 1/4) with tr M⁻¹ = 8.

GPU form. One iteration is one Cholesky of M (O(p³)), one triangular solve of all f_i (O(m p²)), row-norm reductions, one argmax and one argmin over the support; batched designs use [batch, p, p] factors.

Not covered. No convergence rate is claimed (Q3 of #1061 unanswered). Entropic mirror ascent has only a conditional guarantee on {M ⪰ δI}; its step rule is a separate [Math] question.

Verification (Architect, 2026-12-05). NumPy float64, 3000 seeded instances with m ≤ 8, p ∈ {2, 3}, criteria D/A/I (one third with rank-one B), toward and away: the closed-form step is never worse than a golden-section line search to 1e-13 by more than 4.3e-14 (relative); Σ w_i d_i = p and Σ w_i h_i = C to 1.7e-13; the rank-one inverse against a fresh product to 3.7e-12; the D and A/I efficiency inequalities hold for 45000 random competitor designs (0 violations). Hand cases recomputed in exact Fractions (D, the A toward derivative) and float64 (A away step, 4e-15).

## §174 — Monotone multiplicative algorithms for D/A/I approximate designs (PROVED; [Math] #1108)

Setting. As §172: candidates f_i ∈ ℝ^p, w ∈ Δ_m, M(w) = Σ w_i f_i f_iᵀ ≻ 0, d_i = f_iᵀ M⁻¹ f_i (Σ w_i d_i = p), B = G Gᵀ ⪰ 0, B ≠ 0, h_i = ‖Gᵀ M⁻¹ f_i‖² = f_iᵀ M⁻¹ B M⁻¹ f_i (Σ w_i h_i = C = tr(B M⁻¹)); A is B = I. Start from strictly positive weights with M(w₀) ≻ 0; rows f_i = 0 may be removed.

D rule (PROVED). w_i⁺ = w_i d_i / p. Then log det M(w⁺) − log det M(w) ≥ p·KL(w⁺ ‖ w) ≥ 0 (Cauchy–Binet: det M(w) = Σ_{|S|=p} det(F_S)² Π_{i∈S} w_i; Jensen on the normalized terms q_S, in which index i appears with total probability w_i d_i). Equality iff w⁺ = w, i.e. d_i = p on the support; with full support this is global D-optimality.

A/I rule (PROVED). v_i = w_i √h_i / Σ_j w_j √h_j. Proof: for w > 0, C(w) = min { Σ ‖a_i‖² / w_i : Σ f_i a_iᵀ = G }, attained at a_i = w_i Gᵀ M⁻¹ f_i; hence C(v) ≤ Σ w_i² h_i / v_i = (Σ w_i √h_i)² ≤ Σ w_i h_i = C(w) (Cauchy–Schwarz), whenever M(v) ≻ 0. More generally v ∝ w h^λ, 0 < λ < 1, is monotone by the same surrogate (E_w[h^λ] E_w[h^{1−λ}] ≤ E_w[h], Chebyshev). Equality iff h is constant on the support.
Singular B. Some h_i may vanish and the raw update can be singular: f₁ = e₁, f₂ = e₂, B = e₁e₁ᵀ, w = (1/2, 1/2) gives h = (4, 0), v = (1, 0) singular. The damped step w⁺ = (w + v)/2 keeps M ≻ 0 and is monotone (convexity of the surrogate): here w⁺ = (3/4, 1/4) and C falls from 2 to 4/3. Rule for code: undamped square-root step for A (B = I) and for I with B ≻ 0; damped step (w + v)/2 for I whenever B is singular.

Burg mirror step (PROVED, not used by default). f = −log det M is 1-smooth relative to H(w) = −Σ log w_i on the interior of Δ_m (Hessian form ‖P D Pᵀ‖_F² ≤ Σ z_i²/w_i²); the step v_i = 1 / (1/w_i − d_i + ν), ν chosen so Σ v_i = 1 with all denominators positive, gives f(w_T) − f(u) ≤ D_H(u, w₀)/T for interior u. Shannon entropy admits no global relative-smoothness constant (p = 1, f = (1, 0): ratio (1 − x)/x).

Not proved. No iteration bound to a certificate 1 − ε is proved for the multiplicative rules (the Architect verifier observed the damped rule still below 1 − 1e-6 after 300 iterations on 134 of 300 random instances); code stops on the §172 certificate or max_iter and returns the design as-is. No Armijo rule.

Cost per iteration. One Cholesky M = LLᵀ, one triangular solve L Y = Fᵀ (d_i = ‖Y_i‖²); for A/I a second solve Lᵀ Z = Y and h_i = ‖Gᵀ Z_i‖²; O(m p² + p³) plus O(m p r) for rank-r G; O(m) reductions and weight updates.

Exact oracle. f(x) = (1, x, x²), x ∈ {−1, 0, 1}, w₀ = (1/2, 1/4, 1/4): det M₀ = 1/8, d = (2, 4, 4); D step → (1/3, 1/3, 1/3), det M = 4/27. C₀ = tr M₀⁻¹ = 11, h = (2, 32, 8); A step → (1/4, 1/2, 1/4), C = 8.

Verification. Architect (2026-12-07, fresh verifier): hand case exact in Fraction; D and A/I monotonicity on 300 seeded instances (m ≤ 50, p ≤ 4) × 300 iterations for B = I, rank-one and random-rank B, rules λ ∈ {0.3, 0.5, 0.7, 1} and damped: 0 violations except float64 increases ≤ 1.7e-13 relative after convergence, confirmed ≤ 1e-47 at 50 digits (rounding); surrogate inequality for λ ∈ {0.1, …, 0.9}: 0 violations; singular example reproduced; Burg inequality on 15 000 directions and the mirror step's descent inequality on 60 000 steps: 0 violations; Shannon counterexample confirmed. PASS.

## §177 — E-optimal approximate designs: equivalence theorem with multiplicity, saddle form, Euclidean extragradient with a duality-gap certificate (PROVED; [Math] #1101)

Setting. Candidates f_1..f_N ∈ ℝ^p, w ∈ Δ_N, M(w) = Σ_i w_i f_i f_iᵀ, A_i = f_i f_iᵀ, spectraplex S = {E ⪰ 0, tr E = 1}, Φ_E(w) = λ_min(M(w)).

Equivalence and duality (PROVED). min_{E∈S} tr(E M) = λ_min(M), attained exactly by E supported on the minimum eigenspace. V = max_w min_E tr(E M(w)) = min_E max_i f_iᵀ E f_i (Sion 1958, Theorem 3.4: compact convex domains, bilinear payoff), both attained. w* is E-optimal iff some E ∈ S supported on the minimum eigenspace of M(w*) has max_i f_iᵀ E f_i ≤ λ_min(M(w*)) (then = V). For any feasible pair: L = λ_min(M(w)) ≤ V ≤ U = max_i f_iᵀ E f_i; the absolute gap U − L bounds the suboptimality of both, and if V > 0 the E-efficiency λ_min(M(w))/V ≥ L/U (the certificate code reports). V = 0 (non-spanning candidates): report the absolute gap only. A single minimum eigenvector does not suffice in general (oracle (c)).

Euclidean extragradient (PROVED). z = (w, E) ∈ Δ_N × S with the Frobenius/Euclidean product norm; F(w, E) = (−(f_iᵀ E f_i)_i, M(w)), monotone and skew. Lipschitz bound L_bd = (Σ_i ‖f_i‖⁴)^{1/2} (≤ √N max_i ‖f_i‖²; max_i ‖f_i‖² alone is not a valid bound in this norm). η = 1/L_bd; y_t = P(z_t − ηF(z_t)), z_{t+1} = P(z_t − ηF(y_t)); the averaged ȳ_T = (1/T) Σ_{t<T} y_t has gap U − L ≤ 2/(η T) = 2 L_bd / T (each factor has squared diameter ≤ 2). No last-iterate rate. Relative target 1 − δ: run until U − L ≤ δ ℓ for a known ℓ ≤ V, e.g. ℓ = λ_min(M(uniform)); in code, stop on the computed L/U ≥ 1 − δ.
Projections (PROVED). Simplex: x_i = max(a_i − θ, 0) with θ fixed by Σ x_i = 1 (sort). Spectraplex: eigendecompose the symmetric argument, project the eigenvalues onto the simplex, reassemble. Per iteration: two K/K* applications (M(w) = Fᵀ diag(w) F, (f_iᵀ E f_i)_i = rowsum((F E) ∘ F)), two projections per block; O(N p² + p³ + N log N). Batching: rows [B, N, p], weights [B, N], E and M [B, p, p]; B is limited by memory only.

Exact oracles (basis as stated; PROVED, Architect-recomputed in Fraction / sympy).
(a) f = (1, x, x²) on {−1, −1/2, 0, 1/2, 1}: w* = (1/5, 0, 3/5, 0, 1/5), M = [[1, 0, 2/5], [0, 2/5, 0], [2/5, 0, 2/5]], eigenvalues 6/5, 2/5, 1/5; E = vvᵀ/5, v = (1, 0, −2); sensitivities (1/5, 1/20, 1/5, 1/20, 1/5); V = 1/5.
(b) f = (1, x, y, x², xy, y²) on {−1, 0, 1}² (lexicographic order (−1,−1), (−1,0), …, (1,1)): w* = (1, 2, 1, 2, 8, 2, 1, 2, 1)/20; 20 M = [[20,0,0,8,0,8],[0,8,0,0,0,0],[0,0,8,0,0,0],[8,0,0,8,0,4],[0,0,0,0,4,0],[8,0,0,4,0,8]]; characteristic polynomial ∝ (5λ − 7)(5λ − 2)²(5λ − 1)³, so λ_min = 1/5 with multiplicity 3; E = (vvᵀ + uuᵀ)/5, v = (1,0,0,−1,0,−1), u = (0,0,0,1,0,−1), tr E = 1; f_iᵀ E f_i = 1/5 at all nine points, V = 1/5, gap 0. On [−1, 1]²: fᵀEf = [(1 − X − Y)² + (X − Y)²]/5 = [2(X − ½)² + 2(Y − ½)²]/5 ≤ 1/5 with X = x², Y = y², so the same E certifies the continuous square.
(c) p = 2, unit rows at angles 0, π/3, 2π/3, uniform weights: M = I/2, V = 1/2 with E = I/2; every single unit eigenvector v has max_i (f_iᵀ v)² ≥ 3/4 > 1/2, so every pure eigenvector fails and the mixture passes.

Verification. Architect (2026-12-07, fresh verifier, Fraction + float64): (a) and (c) exact; L ≤ V ≤ U and L/U ≤ efficiency on all instances; extragradient ergodic gap ≤ 2 L_bd/T on 40 instances (p ≤ 6, N ≤ 49), max ratio 0.23. Architect (2026-12-08, sympy): (b) M, characteristic polynomial, Mv = v/5, Mu = u/5, tr E = 1 and the nine sensitivities 1/5 exact; square bound by expansion 2X² − 2X + 2Y² − 2Y + 1 ≤ 1. Sion reference OBSERVED (checked by the Mathematician in the publisher PDF). PASS.

## §183 — E-optimal designs: adaptive Euclidean extragradient and entropic mirror-prox with explicit gap bounds (PROVED; [Math] #1274)
Setting (§177 notation): A_i = f_i f_iᵀ, M(w) = Σ_i w_i A_i, F(w, E) = (−(f_iᵀ E f_i)_i, M(w)) on Δ_N × S, skew and monotone; L_bd = (Σ_i ‖f_i‖⁴)^{1/2}, R = max_i ‖f_i‖². Start z_0 = (1/N, I/p). Both methods average the predictors y_t with weights η_t: (w̄, Ē) = Σ_t η_t y_t / Σ_t η_t; certificate L = λ_min(M(w̄)) ≤ V ≤ U = max_i f_iᵀ Ē f_i (weak duality, as §177).

(a) Adaptive Euclidean extragradient. Norm (‖w‖₂² + ‖E‖_F²)^{1/2}; exact Lipschitz constant ‖A‖_{2→F} ≤ L_bd. Step t, trial η: y = Proj(z − η F(z)); accept iff η ‖F(y) − F(z)‖ ≤ ‖y − z‖; then z⁺ = Proj(z − η F(y)). Trials: first 1/L_bd, afterwards twice the previous accepted step, halved on each rejection. Every trial ≤ 1/L is accepted, so η_t ≥ 1/(2 L_bd). Bound: U − L ≤ D²/(2 Σ_t η_t) with D² = 2·[N > 1] + 2·[p > 1] (product-domain diameter squared), hence U − L ≤ 4 L_bd / T.
(b) Entropic mirror-prox. Norm (‖w‖₁² + ‖E‖_*²)^{1/2}, dual (‖a‖_∞² + ‖B‖_op²)^{1/2}; Lipschitz constant R (exact in the ambient space). H(w, E) = Σ w_i log w_i + tr(E log E) is 1-strongly convex in this norm (classical and quantum Pinsker). Prox from base z = (w, E) with direction (a, B): w'_i ∝ w_i exp(−η a_i), E' = exp(log E − η B)/tr exp(log E − η B); y = prox_z(η F(z)), z⁺ = prox_z(η F(y)). Same acceptance test in the primal/dual norms, same trial rule started at 1/R, so η_t ≥ 1/(2R) (≥ 1/R in exact dyadic arithmetic). Bound: U − L ≤ (log N + log p)/Σ_t η_t ≤ 2 R (log N + log p)/T, natural logarithms; sup_u D_H(u, z_0) = log N + log p exactly. Iterations to U − L ≤ 10⁻³ V (V > 0): T ≥ ⌈2 R (log N + log p)/(10⁻³ V)⌉ suffices; no bound in N, p alone (V/R can be arbitrarily small).
(c) Slack. Accepting with η‖ΔF‖ ≤ ‖y − z‖ + s_t adds D Σ_t s_t / Σ_t η_t to either bound (Euclidean D = 2, entropic D ≤ √8); s_t = 10⁻¹³ η_t adds at most 3·10⁻¹³. This does not certify float64 rounding in prox, eigenvalues or operator evaluations; the reported L, U are recomputed from (w̄, Ē) and are float64 bounds, not interval certificates.
(d) Oracle (§177 (a)): f = (1, x, x²) on {−1, −1/2, 0, 1/2, 1}, V = 1/5, R = 3, L_bd² = 2873/128; worst-case entropic count ⌈30000 log 15⌉ = 81242 for gap 10⁻³ V. Recommendation (CONJECTURE, not proved): entropic geometry for large N and small p (step depends on R, not √N); keep the Euclidean adaptive method as a baseline. Implementation note: keep logits (log w, log E) and form w, E by softmax / eigendecomposition to avoid underflow.
Verification. Architect 2026-12-09 (fresh verifier): oracle (a) exact in Fraction; Lipschitz bounds on 300 exact rational and 20 000 float64 pairs (max ratio 1 + 2·10⁻¹⁶); both methods on oracle (a) (3000 iterations) and 20 random instances (N 21–190, p 2–6, four rescaled by 10^±2, 600 iterations): L ≤ V ≤ U and the stated bound at every iteration, no violation; min η·L_bd = 1.000, min η·R = 1.000. Doubling is rejected almost every iteration (≈ one extra trial per step).
