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
