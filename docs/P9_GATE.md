# P9 gate — robust and game-theoretic design

Gate text for P9 work. Each section records verified mathematics: the Mathematician's answer, the Architect's independent verification, and the exact oracles that code must reproduce. Numbering continues from `P5_GATE.md`. Finite-scenario standardized maximin (§161–§165) is in `P3_GATE.md`.

## §175 — Standardized maximin D-efficiency over a parameter box: continuum upper bound, box lower bound, reductions, Michaelis–Menten local optimum, equivalence theorem (PROVED; [Math] #1052)

Notation. Finite candidates x_1..x_m; f(x, θ) ∈ ℝ^p; M(w, θ) = Σ w_i f(x_i, θ) f(x_i, θ)ᵀ; c(θ) = max_v log det M(v, θ); l(w, θ) = (log det M(w, θ) − c(θ))/p; L_Θ(w) = inf_{θ∈Θ} l(w, θ); τ*_Θ = sup_v L_Θ(v); R_Θ(w) = exp L_Θ(w). Θ is a compact box.

Upper bound (PROVED). For any θ_1..θ_K ∈ Θ, any simplex λ and any w with M(w, θ_j) ≻ 0: τ*_Θ ≤ U(w, λ) = Σ_j λ_j l(w, θ_j) + log max_i h_i, h_i = p⁻¹ Σ_j λ_j f(x_i, θ_j)ᵀ M(w, θ_j)⁻¹ f(x_i, θ_j) (the §161 bound; AM–GM on the eigenvalues of M(w)^{−1/2} M(v) M(w)^{−1/2} gives l_j(v) − l_j(w) ≤ log(tr(M(w)⁻¹ M(v))/p), then L_Θ(v) ≤ Σ_j λ_j l_j(v)). With enclosed normalizers a_j ≤ c(θ_j) ≤ b_j use a_j in U. Finite sampled minima of l are upper, not lower, bounds on L_Θ(w).

Box lower bound (PROVED). Sub-box with centre θ₀, half-widths r_j, r = ‖r‖₂; f(x_i, ·) C² with Hessian operator-norm bound H_i on the box. e_i = ‖J_i(θ₀)‖₂ r + H_i r²/2 bounds ‖f_i(θ) − f_i(θ₀)‖; ρ_i = 2‖f_i(θ₀)‖ e_i + e_i² bounds ‖f_i f_iᵀ(θ) − f_i f_iᵀ(θ₀)‖₂; ρ_w = Σ w_i ρ_i, ρ = max_i ρ_i.
(i) If λ_min(M(w, θ₀)) > ρ_w: log det M(w, θ) ≥ D_lo = Σ_a log(λ_a(M(w, θ₀)) − ρ_w) on the box (Weyl); otherwise D_lo = −∞ (subdivide).
(ii) For a fixed design q with M(q, θ₀) ⪰ δI, δ > 0 (uniform q if the candidates span): c(θ) ≤ b₀ + p log(1 + ρ/δ) on the box, where b₀ ≥ c(θ₀), e.g. b₀ = log det M(q, θ₀) + p log(max_i d_i(q, θ₀)/p).
(iii) L_box = (D_lo − b₀)/p − log(1 + ρ/δ) ≤ inf_box l(w, θ).
Branch and bound: keep the incumbent sampled upper bound (min over centres of (log det M(w, θ₀) − a₀)/p with a₀ ≤ c(θ₀)); split the box with the lowest L_box along its longest edge; discard boxes with L_box ≥ incumbent; stop when incumbent − min L_box ≤ tolerance. Under compactness, C² features and uniform positive definiteness of M(w, ·) and M(q, ·), ρ, ρ_w = O(r) and the gap is O(max radius) + O(normalizer tolerance). exp(min L_box − U) is a certified lower bound on R_Θ(w)/R*_Θ.
Practical note (Architect verifier). The absolute Weyl bound is loose: on Michaelis–Menten (a, b) ∈ [0.5, 2] × [0.1, 1] every box was −∞ at half-width ≥ 1e-2, median gap 1.57 / 0.66 / 0.074 at half-widths 3e-3 / 1e-3 / 1e-4; reduce scale parameters first (below). A relative perturbation bound is an open improvement ([Math] #1052 remainder).
Arithmetic. Exact-arithmetic statements; float64 results are float64 bounds, not interval certificates (§166 convention).

Reductions (PROVED). If η(x, θ) = θ₁ g(x, ψ), then f(x, θ) = T(θ₁) f(x, (1, ψ)) with T = diag(1, θ₁ I), so l(w, θ) does not depend on θ₁ ≠ 0; any nonsingular θ-dependent transformation common to all x cancels in l. Michaelis–Menten: u = x/θ₂ gives a θ₁/θ₂ factor that cancels, but the design domain becomes [0, x_max/θ₂]; θ₂ cannot be removed for a fixed physical domain.

Michaelis–Menten local D-optimum (PROVED). η = a x/(b + x), x ∈ [0, 1], a ≠ 0, b > 0, f = (x/(b + x), −a x/(b + x)²). The local D-optimal design puts mass 1/2 at x = b/(1 + 2b) and 1/2 at x = 1 (sensitivity 2(L₁² + L₂²) ≤ 2 with L₁ = 4u(1 − u), L₂ = u(2u − 1), u = z/Z, z = x/(b + x), Z = 1/(b + 1); 1 − L₁² − L₂² = (1 − u)(u − 1/2)²(20u + 4)). det M* = a²/(64 b² (b + 1)⁶), c(θ) = log det M*; a = b = 1: support (1/3, 1), det M* = 1/4096, c = −12 log 2. For the equal-weight design on (x, 1): D-efficiency = 4b(b + 1)x(1 − x)/(b + x)².

Equivalence theorem (PROVED). Θ compact, f continuous, the uniform design spanning at every θ, w* with M(w*, θ) ≻ 0 on Θ; active set A = {θ : l(w*, θ) = L_Θ(w*)}; d(θ)_i = f(x_i, θ)ᵀ M(w*, θ)⁻¹ f(x_i, θ)/p (so w*·d(θ) = 1). The directional derivative of L_Θ at w* toward v is min_{θ∈A} d(θ)·(v − w*). w* is standardized maximin optimal iff there is a probability measure λ on A with h = ∫ d(θ) dλ satisfying max_i h_i ≤ 1 (then max_i h_i = 1); by Carathéodory λ can be taken with at most m atoms (affine dimension of d(A) plus 1). No p-only support bound (e.g. p(p + 1)/2 + 1) is claimed. A measure not supported on A certifies nothing exactly; use the upper bound instead.

Not yet answered ([Math] #1052 remainder). The continuum standardized maximin designs for b ∈ [1/10, 1] and [1/2, 2] (support, weights, R*_Θ), and R_Θ of the uniform design on {0.1, …, 1.0} with its minimizing b, to 10 digits; any p-only support bound.

Verification. Architect (2026-12-07, fresh verifier, Fraction / numpy / scipy / sympy): AM–GM and trace identity in 2000 exact rational cases; U ≥ L over a 200-point θ grid for 20 000 random designs (min margin 0.246) and U − τ ≥ 0.0205 at a near-optimal Michaelis–Menten maximin design (3000 random (w, λ)); ‖ffᵀ − f₀f₀ᵀ‖ bound 0 violations in 20 000 cases; L_box ≤ grid minimum and the normalizer bound on random sub-boxes for Michaelis–Menten and Emax θ₀ + θ₁x/(θ₂ + x); θ₁-invariance to 5.9e-14; sympy identity exact; max sensitivity 2.0000000000000004 on a 10⁶ + 1 point grid for six (a, b); det M* to 3e-12 and 1/4096 exact; efficiency formula to 4e-10; equivalence theorem on a 5-scenario, 8-candidate Michaelis–Menten case (SLSQP optimum −0.189242, active {0.1, 2}, LP λ with max h = 1 + 4.6e-8, directional derivatives to 2.4e-7). PASS for all claims marked PROVED.

## §176 — Relative box bound; Michaelis–Menten standardized maximin designs over b (PROVED / OBSERVED; [Math] #1052)

Notation as §175; W = M(w, θ₀)^{−1/2}; sub-box with centre θ₀, half-widths r_j, r = ‖r‖₂; J_i = J_i(θ₀); H_i as in §175.

Relative numerator (PROVED). t_i = ‖W J_i‖₂ r + ‖W‖₂ H_i r²/2 bounds ‖W(f_i(θ) − f_i(θ₀))‖ on the box. With g_i = W f_i(θ₀) and s = (Σ_i w_i t_i²)^{1/2}, ε_w = min(Σ_i w_i (2‖g_i‖ t_i + t_i²), 2s + s²) bounds ‖E‖₂, E = W(M(w, θ) − M(w, θ₀))W = Σ_i w_i (g_i d_iᵀ + d_i g_iᵀ + d_i d_iᵀ), d_i = W(f_i(θ) − f_i(θ₀)) (second form: G = [√w_i g_i] has GGᵀ = I and ‖D‖₂ ≤ ‖D‖_F ≤ s). If ε_w < 1: M(w, θ) ⪰ (1 − ε_w) M(w, θ₀), so log det M(w, θ) ≥ N_rel = log det M(w, θ₀) + p log(1 − ε_w) on the box; otherwise N_rel = −∞.
Relative normalizer (PROVED). For a design q with Q = M(q, θ₀) ≻ 0, whiten with Q^{−1/2}: g_i^q = Q^{−1/2} f_i(θ₀), t_i^q = ‖Q^{−1/2} J_i‖₂ r + ‖Q^{−1/2}‖₂ H_i r²/2, κ = max_i (2‖g_i^q‖ t_i^q + (t_i^q)²), the maximum over all candidates (not only the support of w). Then M(v, θ) ⪯ M(v, θ₀) + κQ = (1 + κ) M((v + κq)/(1 + κ), θ₀) for every design v, so c(θ) ≤ b₀ + p log(1 + κ) on the box for any b₀ ≥ c(θ₀).
Combined box lower bound (PROVED). With D_lo, ρ, δ ≤ λ_min(Q) for the same q and b₀ from §175: L_box = (max(N_rel, D_lo) − b₀)/p − log(1 + min(κ, ρ/δ)) ≤ inf_box l(w, θ); it is never below the §175 bound. ε_w, κ = O(r) under the §175 assumptions, so the §175 branch-and-bound convergence holds. Exact-arithmetic statements; float64 values are float64 bounds, not interval certificates.

Michaelis–Menten, b ∈ Θ_b = [β₁, β₂] (a cancels, §175). Two-point designs (PROVED): at fixed support equal weights maximize det M; an upper point y ∈ (x, 1) can be moved to 1 without decreasing det M (∂_y [y(y − x)/(b + y)²] = (y(2b + x) − bx)/(b + y)³ > 0 for y > x); ∂_b R_b(x) = 4x(1 − x)(x + (2x − 1)b)/(b + x)³, so min_b R_b(x) is attained at an endpoint; the best two-point design puts mass 1/2 at 1 and at x* = (β₂√(β₁(β₁ + 1)) − β₁√(β₂(β₂ + 1)))/(√(β₂(β₂ + 1)) − √(β₁(β₁ + 1))), where R_{β₁}(x*) = R_{β₂}(x*).
- Θ_b = [1/2, 2]: x* = (3√2 − 2)/7 = 0.3203772410…, R = 12√2 − 16 = 0.9705627484771… (both exact, sympy). Standardized maximin optimal (OBSERVED certificate): λ = 1/2 at b = 1/2 and 1/2 at b = 2, max_x h = 1 at x = 1 on a 10⁶-point x grid; an independent 3-point SLSQP solve (200 b constraints, 20 starts) returns support {0.32037724, 1}, weights (1/2, 1/2), third weight 1.5e-7.
- Θ_b = [1/10, 1]: the best two-point design (x* = 0.1757340838…, R = 0.8382915988…) is not optimal (PROVED from the OBSERVED violation): the active set is both endpoints, and every endpoint measure gives max_x h ≥ 1.0036 (1.0057610037 at x ≈ 0.27512 for λ = (1/2, 1/2)). Numerical optimum (OBSERVED, not certified): support ≈ (0.137049, 0.256884, 1), weights ≈ (0.29485, 0.21431, 0.49084), R*_Θ ≈ 0.83924811, active set {1/10, 1}, endpoint λ ≈ (0.496, 0.504) with max h ≈ 1.00012. Ten digits and the certificate remain open ([Math] #1052).
Uniform design on X = {0.1, 0.2, …, 1.0}, Θ_b = [1/10, 1] (OBSERVED, 10⁶-point b grid): with the continuum normalizer 1/(64 b²(b + 1)⁶), R_Θ = 0.6503512198 at b = 1/10; with the finite-X normalizer (D-optimum on X by the multiplicative algorithm), R_Θ = 0.6569204241 at b = 1/10. The finite D-optimum on X is the best equal-weight pair (x_i, 1) at b = 0.1, 0.4, 0.7, 1.0 but not near b ≈ 0.19–0.21 and 0.47–0.51 (e.g. b = 0.2: weights (0.2525, 0.2525, 0.4949) on {0.1, 0.2, 1}, log det 0.01005 above the best pair).

Verification. Architect (2026-12-08, fresh verifier, sympy / numpy / scipy): t_i, ‖E‖ ≤ ε_w and ≤ 2s + s², GGᵀ = I, M(v, θ) ⪯ M(v, θ₀) + κQ and L_box ≤ the grid minimum of l on 150 + 150 random sub-boxes of Michaelis–Menten (p = 2), Emax (p = 3) and a p = 4 feature model (worst margins −1.0e-5, −6.5e-3, −3.9e-3, −1.35e-7, −0.0164); relative bound tighter than the §175 bound on 86/86 usable boxes (78 with D_lo = −∞), ε_w ≥ 1 on 64/150; derivative identities by sympy; Michaelis–Menten numbers reproduced to all printed digits. PASS for all claims marked PROVED; OBSERVED values recomputed.

## §178 — Michaelis–Menten standardized maximin D-optimal design for b ∈ [1/10, 1]: three-point optimum, stationarity system, polynomial sign certificate (PROVED conditional / OBSERVED; [Math] #1052)

Notation as §175–§176, a = 1 (a cancels), f(t, b) = (t/(b + t), −t/(b + t)²), t ∈ [0, 1], c(b) = log(1/(64 b²(b + 1)⁶)), l(w, b) = (log det M(w, b) − c(b))/2, R_Θ(w) = exp min_{b∈[1/10,1]} l(w, b).

Stationarity system (PROVED). Support (x, y, 1), weights (u, v, 1 − u − v), endpoint measure λ = (λ_{1/10}, λ_1). With M_b = M(w, b) and H(t) = Σ_{b∈{1/10,1}} λ_b f(t, b)ᵀ M_b⁻¹ f(t, b)/2, solve
l(w, 1/10) = l(w, 1), H(x) = 1, H(y) = 1, H′(x) = 0, H′(y) = 0.
H(1) = 1 then follows from Σ_i w_i H(t_i) = Σ_b λ_b tr(I₂)/2 = 1 and 1 − u − v > 0.

Sign certificate (PROVED, conditional on an exact root). With D(t) = (t + 1/10)⁴(t + 1)⁴, P(t) = D(t)(1 − H(t)) has degree ≤ 8 and, at an exact root, P = (1 − t)(t − x)²(t − y)² Q(t), deg Q ≤ 3; if Q has positive coefficients then H ≤ 1 on [0, 1] with equality exactly at {x, y, 1}. Parameter side: R_b² = N_b/D_b (two-column Cauchy–Binet), D_b = Π_i (b + t_i)⁴, N_b = 64 b²(b + 1)⁶ Σ_{i<j} w_i w_j t_i² t_j² (t_i − t_j)² (b + t_k)⁴ (k the remaining index); at an exact endpoint-equalizing root N_b − R² D_b = (b − 1/10)(1 − b) Q_b(b), deg Q_b ≤ 10; if Q_b has positive coefficients, R_b > R for every interior b, so the active set is exactly {1/10, 1}. Then for any design ν: min_b l(ν, b) ≤ Σ_b λ_b l(ν, b) ≤ log R + ∫H dν − 1 ≤ log R (§175 tangent inequality, log z ≤ z − 1): the three-point design is globally optimal, with upper support point exactly 1.
Status (CONJECTURE, numerically certain). Existence of the exact root and the coefficient signs at it are not interval-certified; at the 65-digit numerical root Q = (58.32596757957729, 31.667397431573846, 5.436251635341761, 0.08068174812137308) and Q_b's 11 coefficients (smallest 1.0820071807075919e-5, largest 5.031355785997423) are all positive, with division remainders ≤ 4.6e-64 and root errors ≈ 1e-36.

Oracle (OBSERVED, mpmath at 65–70 digits; residual ≤ 1e-60).
x = 0.1370488840391002655890
y = 0.2568838767596009772494
upper support = 1
u = 0.2948475972278507908483
v = 0.2143090472459955315307
1 − u − v = 0.4908433555261536776210
λ_{1/10} = 0.4957642087062017236479, λ_1 = 0.5042357912937982763521
R*_Θ = 0.8392481081545344667712
The best two-point design (§176: R = 0.8382915988) is 0.11 % below.

Verification. Architect (2026-12-08, fresh verifier, numpy / scipy / mpmath / sympy): on a 10⁵-point b grid min l − log R* = −6.1e-16 (at b = 1), l(w*, 1/10) − l(w*, 1) = 6.9e-16, min over b ∈ [0.101, 0.999] exceeds log R* by 1.68e-4 (active set = endpoints); on a 10⁶-point t grid max H = 0.9999999999999996 (at t = 1), H − 1 at the support ≤ 1.3e-15; an independent 4-point SLSQP maximin solve (2001-point b grid, 30 starts) returned R = 0.8392481081545351 (|ΔR| 6.7e-16), collapsing to the same 3 points (fourth weight 2e-23); mpmath (70 digits) reproduced all printed digits (agreement ≤ 2.3e-36); P of degree 8, Q and all 11 Q_b coefficients reproduced and positive; Cauchy–Binet R_b² = N_b/D_b exact at b = 1/10, 3/10, 7/10, 1. PASS for every claim marked PROVED; OBSERVED values reproduced; global optimality is CONJECTURE only for want of an interval enclosure.
