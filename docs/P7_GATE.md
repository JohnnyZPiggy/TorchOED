# P7 gate — Bayesian and adaptive design

Gate text for P7 work. Each section records verified mathematics: the Mathematician's answer, the Architect's independent verification, and the exact oracles that code must reproduce. Numbering continues from `P9_GATE.md`. Implemented estimators: `linear_gaussian_eig`, `nmc_eig`, `pce_eig` (`src/torchoed/bayes.py`).

## §179 — Variational posterior (Barber–Agakov) and marginal EIG bounds: proofs, linear-Gaussian closed forms, bias direction and MC standard error (PROVED; [Math] #1194)

Setting. EIG = I = E_{p(θ)p(y|θ)}[log p(y|θ) − log p(y)] in nats. Linear-Gaussian oracle: θ ~ N(μ, Σ) in ℝ^d, y = Xθ + ε, ε ~ N(0, σ²I_n), Σ ≻ 0, σ² > 0. C = XΣXᵀ + σ²I_n, m₀ = Xμ, K = ΣXᵀC⁻¹, P = Σ − KXΣ = (Σ⁻¹ + σ⁻²XᵀX)⁻¹; θ | y ~ N(Ky + μ − Km₀, P); I = ½ log(det Σ / det P) = ½[log det C − n log σ²].

Posterior lower bound (PROVED). For any conditional density q(θ|y): I − [H(θ) + E log q(θ|y)] = E_y KL(p(θ|y) ‖ q(θ|y)) ≥ 0, equality iff q = p(θ|y) a.s. For q = N(Ay + b, S), S ≻ 0, with r = μ − Am₀ − b and T = P + (A − K)C(A − K)ᵀ + rrᵀ = E[(θ − Ay − b)(θ − Ay − b)ᵀ]:
L(A, b, S) = ½[log det Σ − log det S + d − tr(S⁻¹T)],
maximized uniquely at A* = K, b* = μ − Km₀, S* = P with L = I. Deficit I − L = ½[log(det S/det P) − d + tr(S⁻¹T)]. For S = sI with optimal mean parameters (T = P): deficit ½[d log s − log det P − d + tr(P)/s]; best isotropic s* = tr(P)/d, deficit ½[d log(tr P/d) − log det P] ≥ 0.

Marginal upper bound (PROVED). For any density q(y): U(q) = E log p(y|θ) − E log q(y) = I + KL(p(y) ‖ q(y)) ≥ I. For q = N(m, V), V ≻ 0, W = C + (m − m₀)(m − m₀)ᵀ:
U(m, V) = ½[log det V − n log σ² − n + tr(V⁻¹W)],
minimized (not maximized; U has no finite maximum) uniquely at m* = m₀, V* = C with U = I. Excess U − I = ½[log(det V/det C) − n + tr(V⁻¹W)]; for V = vI with m = m₀: best v* = tr(C)/n, excess ½[n log(tr C/n) − log det C].

MC estimators (PROVED). For a q fixed independently of the evaluation sample and N i.i.d. joint draws (θ_k, y_k): Z_k = log q(θ_k|y_k) − log p(θ_k) (posterior; −log p(θ_k) replaces H(θ) with the same expectation) and Z_k = log p(y_k|θ_k) − log q(y_k) (marginal). The sample mean Z̄ is unbiased for the population bound, so E Z̄ ≤ I (posterior) and E Z̄ ≥ I (marginal); SE = (Σ_k (Z_k − Z̄)²/(N(N − 1)))^{1/2}, whose square is unbiased for Var(Z)/N. Single realizations need not obey L ≤ I ≤ U. A q fitted on the same sample breaks both statements; the bias direction can reverse: fitting only a free posterior-mean intercept (true P, A = K) gives E L̂ = I + d/(2N), fitting only a free marginal mean (true C) gives E Û = I − n/(2N). Code must evaluate with q fixed (trained elsewhere) and must not label a training objective as a bound.

Exact oracle. d = n = 2, X = [[1, −1], [1, 1]], Σ = I, μ = 0, σ = 1: XᵀX = 2I, P = I/3, C = 3I, K = Xᵀ/3, I = log 3. With optimal means (A = K, b = 0, m = 0): posterior L at S = I is 2/3, at S = I/3 is log 3; marginal U at V = 2I is ½ + log 2, at V = 3I (optimum) is log 3.

Verification. Architect (2026-12-08, fresh verifier, numpy / sympy): 50 seeded linear-Gaussian instances (d, n ≤ 4, random Σ, μ, σ², A, b, S, m, V) — closed forms vs MC with N = 10⁶: max |closed − MC|/SE = 3.12; L ≤ I ≤ U on 50/50; equality at the optima to 6e-14; deficit / excess and isotropic formulas to 6e-14. Same-sample bias by simulation (2·10⁵ repetitions, d = 3, n = 2): posterior +0.14977 ± 0.00082 (predicted 0.15, N = 10), +0.03050 ± 0.00038 (0.03, N = 50); marginal −0.09928 ± 0.00067 (−0.10), −0.01963 ± 0.00030 (−0.02); SE² matches the empirical variance of Z̄ (0.0898 vs 0.0916; 0.01790 vs 0.01787). Oracle table exact (sympy). Barber–Agakov (NeurIPS 2003) citation not relied upon. PASS.
