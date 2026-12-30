# P8 / L05 — Amortised Nystrom Preconditioning Across the Swap Neighbourhood (#2545)

## Question
Does one randomized Nystrom preconditioner of $N_0 = \sigma^{-2} U_S U_S^\top$, built once per base and reused across all 49 swap systems $A_j = I + N_0 - \sigma^{-2} U_R U_R^\top$, cut the total column-matvecs (setup included) needed to certify $\Psi(w') - \Psi(w)$ to width $\le \varepsilon/8$ by $\ge 2\times$ on L2?

## Inputs
- Frozen float64 CPU bases B1, B2 ($n=50, m=80, k=8$), L1, L2 ($n=1000, m=2000, k=200$) from `reports/p8-l05-lowrank-differences/probe.py` (`make_base`).
- 49 swap neighbours per base at $r = 4$ (seeds `100000 + 10000*f + 1000*q + j`, $j = 1..49$), $V = \sigma^{-1}[U_{\text{in}}, U_{\text{out}}]$, $X_0 = 0$, $\varepsilon \in \{0.5, 0.1\}$, $\ell \in \{0, 16, 64, 128, 200\}$ (Nystrom seeds `7000 + ell`). Note: on B1 and B2 ($n=50$), reduced QR has $\min(n, \ell) = 50$ columns for $\ell \ge 64$ while setup is still charged $\ell$ per the spec.
- Measured `probe.py` git SHA: `15f4c3a1bf99fd4365f2713d33f9860daf668476` (`189` lines).
- Host: `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`.
- Runtime: wall `42.4139 s`, summed CPU `325.3906 s` (preconditioner apply: wall `1.9522 s`, CPU `13.6406 s`).

## Math Used
- Brackets: first-order §338(b) (`first`: $\ell_1, u_1$) and A1 structured (`struct`: $\ell_2, u_{\text{mat}} = \log\det(I + C + R^\top R)$) via `block_brackets` from `reports/p8-l05-second-order-swap/probe.py`, always using the unpreconditioned explicit residual $R = V - A_j X$.
- Preconditioner: Frangella, Tropp & Udell (2023, *SIAM J. Matrix Anal. Appl.* 44, "Randomized Nystrom preconditioning", Alg. 2.1 and eq. (5.3), $\mu = 1$): $\Omega = \mathrm{qr}(\mathrm{randn}(n, \ell)).Q$, $Y = N_0 \Omega$, $\nu = 2.2\times 10^{-16}\|Y\|_F$, $Y_\nu = Y + \nu \Omega$, $C = \mathrm{chol}(\Omega^\top Y_\nu)$ (upper), $B = Y_\nu C^{-1}$, thin SVD $B = \hat{U} \Sigma V^\top$, $\hat{\Lambda} = \max(0, \Sigma^2 - \nu)$, $P^{-1} z = (\hat{\lambda}_\ell + 1)\hat{U}(\hat{\Lambda} + I)^{-1}\hat{U}^\top z + z - \hat{U}\hat{U}^\top z$.

## Method
For each `(base, ell)`, build $P^{-1}$ once per base (setup cost $\ell$ column-matvecs of $N_0$). For each of the 49 swaps run block PCG on $A_j X = V$ (cap 2000 iterations), recomputing $R = V - A_j X$ (8 column-matvecs) and both brackets at every iteration; stop each bracket at its first iteration with difference width $\le \varepsilon/8$. Total column-matvecs $= \ell + \sum_{\text{swaps}} 16 t$.

## Results (All Rows)
| Base | eps | ell | Bracket | Med iter | Max iter | Total matvecs | Ratio base/ell | Capped | Precond wall (s) | Precond CPU (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 0 | first | 5 | 5 | 3920 | 1.0000 | 0 | 0.0022 | 0.0000 |
| B1 | 0.5 | 0 | struct | 5 | 5 | 3856 | 1.0000 | 0 | 0.0022 | 0.0000 |
| B1 | 0.1 | 0 | first | 5 | 5 | 3920 | 1.0000 | 0 | 0.0022 | 0.0000 |
| B1 | 0.1 | 0 | struct | 5 | 5 | 3888 | 1.0000 | 0 | 0.0022 | 0.0000 |
| B1 | 0.5 | 16 | first | 6 | 6 | 4688 | 0.8362 | 0 | 0.0122 | 0.0625 |
| B1 | 0.5 | 16 | struct | 2 | 3 | 1728 | 2.2315 | 0 | 0.0122 | 0.0625 |
| B1 | 0.1 | 16 | first | 6 | 6 | 4720 | 0.8305 | 0 | 0.0122 | 0.0625 |
| B1 | 0.1 | 16 | struct | 3 | 3 | 2304 | 1.6875 | 0 | 0.0122 | 0.0625 |
| B1 | 0.5 | 64 | first | 6 | 6 | 4400 | 0.8909 | 0 | 0.0138 | 0.0156 |
| B1 | 0.5 | 64 | struct | 2 | 3 | 1776 | 2.1712 | 0 | 0.0138 | 0.0156 |
| B1 | 0.1 | 64 | first | 6 | 6 | 4688 | 0.8362 | 0 | 0.0138 | 0.0156 |
| B1 | 0.1 | 64 | struct | 3 | 3 | 2352 | 1.6531 | 0 | 0.0138 | 0.0156 |
| B1 | 0.5 | 128 | first | 6 | 6 | 4544 | 0.8627 | 0 | 0.0134 | 0.1406 |
| B1 | 0.5 | 128 | struct | 2 | 3 | 1840 | 2.0957 | 0 | 0.0134 | 0.1406 |
| B1 | 0.1 | 128 | first | 6 | 6 | 4800 | 0.8167 | 0 | 0.0134 | 0.1406 |
| B1 | 0.1 | 128 | struct | 3 | 3 | 2416 | 1.6093 | 0 | 0.0134 | 0.1406 |
| B1 | 0.5 | 200 | first | 6 | 6 | 4584 | 0.8551 | 0 | 0.0127 | 0.1719 |
| B1 | 0.5 | 200 | struct | 2 | 3 | 1912 | 2.0167 | 0 | 0.0127 | 0.1719 |
| B1 | 0.1 | 200 | first | 6 | 6 | 4872 | 0.8046 | 0 | 0.0127 | 0.1719 |
| B1 | 0.1 | 200 | struct | 3 | 3 | 2488 | 1.5627 | 0 | 0.0127 | 0.1719 |
| B2 | 0.5 | 0 | first | 5 | 5 | 3920 | 1.0000 | 0 | 0.0013 | 0.0312 |
| B2 | 0.5 | 0 | struct | 5 | 5 | 3920 | 1.0000 | 0 | 0.0013 | 0.0312 |
| B2 | 0.1 | 0 | first | 5 | 5 | 3920 | 1.0000 | 0 | 0.0013 | 0.0312 |
| B2 | 0.1 | 0 | struct | 5 | 5 | 3920 | 1.0000 | 0 | 0.0013 | 0.0312 |
| B2 | 0.5 | 16 | first | 6 | 6 | 4720 | 0.8305 | 0 | 0.0136 | 0.1094 |
| B2 | 0.5 | 16 | struct | 5 | 6 | 3936 | 0.9959 | 0 | 0.0136 | 0.1094 |
| B2 | 0.1 | 16 | first | 6 | 6 | 4720 | 0.8305 | 0 | 0.0136 | 0.1094 |
| B2 | 0.1 | 16 | struct | 5 | 6 | 4112 | 0.9533 | 0 | 0.0136 | 0.1094 |
| B2 | 0.5 | 64 | first | 6 | 6 | 4768 | 0.8221 | 0 | 0.0121 | 0.0312 |
| B2 | 0.5 | 64 | struct | 5 | 6 | 3984 | 0.9839 | 0 | 0.0121 | 0.0312 |
| B2 | 0.1 | 64 | first | 6 | 6 | 4768 | 0.8221 | 0 | 0.0121 | 0.0312 |
| B2 | 0.1 | 64 | struct | 5 | 6 | 4144 | 0.9459 | 0 | 0.0121 | 0.0312 |
| B2 | 0.5 | 128 | first | 6 | 6 | 4832 | 0.8113 | 0 | 0.0132 | 0.0938 |
| B2 | 0.5 | 128 | struct | 5 | 6 | 3888 | 1.0082 | 0 | 0.0132 | 0.0938 |
| B2 | 0.1 | 128 | first | 6 | 6 | 4832 | 0.8113 | 0 | 0.0132 | 0.0938 |
| B2 | 0.1 | 128 | struct | 5 | 6 | 4192 | 0.9351 | 0 | 0.0132 | 0.0938 |
| B2 | 0.5 | 200 | first | 6 | 6 | 4904 | 0.7993 | 0 | 0.0123 | 0.0938 |
| B2 | 0.5 | 200 | struct | 5 | 6 | 3992 | 0.9820 | 0 | 0.0123 | 0.0938 |
| B2 | 0.1 | 200 | first | 6 | 6 | 4904 | 0.7993 | 0 | 0.0123 | 0.0938 |
| B2 | 0.1 | 200 | struct | 5 | 6 | 4248 | 0.9228 | 0 | 0.0123 | 0.0938 |
| L1 | 0.5 | 0 | first | 10 | 10 | 7840 | 1.0000 | 0 | 0.0063 | 0.0156 |
| L1 | 0.5 | 0 | struct | 5 | 5 | 3920 | 1.0000 | 0 | 0.0063 | 0.0156 |
| L1 | 0.1 | 0 | first | 12 | 12 | 9408 | 1.0000 | 0 | 0.0063 | 0.0156 |
| L1 | 0.1 | 0 | struct | 6 | 6 | 4704 | 1.0000 | 0 | 0.0063 | 0.0156 |
| L1 | 0.5 | 16 | first | 12 | 13 | 9712 | 0.8072 | 0 | 0.0539 | 0.2812 |
| L1 | 0.5 | 16 | struct | 5 | 5 | 3936 | 0.9959 | 0 | 0.0539 | 0.2812 |
| L1 | 0.1 | 16 | first | 15 | 15 | 11744 | 0.8011 | 0 | 0.0539 | 0.2812 |
| L1 | 0.1 | 16 | struct | 6 | 6 | 4720 | 0.9966 | 0 | 0.0539 | 0.2812 |
| L1 | 0.5 | 64 | first | 13 | 13 | 10128 | 0.7741 | 0 | 0.0710 | 0.5469 |
| L1 | 0.5 | 64 | struct | 5 | 5 | 3984 | 0.9839 | 0 | 0.0710 | 0.5469 |
| L1 | 0.1 | 64 | first | 14 | 17 | 11488 | 0.8189 | 0 | 0.0710 | 0.5469 |
| L1 | 0.1 | 64 | struct | 6 | 6 | 4768 | 0.9866 | 0 | 0.0710 | 0.5469 |
| L1 | 0.5 | 128 | first | 12 | 14 | 9536 | 0.8221 | 0 | 0.1105 | 0.8906 |
| L1 | 0.5 | 128 | struct | 5 | 5 | 4032 | 0.9722 | 0 | 0.1105 | 0.8906 |
| L1 | 0.1 | 128 | first | 16 | 16 | 12544 | 0.7500 | 0 | 0.1105 | 0.8906 |
| L1 | 0.1 | 128 | struct | 5 | 7 | 4352 | 1.0809 | 0 | 0.1105 | 0.8906 |
| L1 | 0.5 | 200 | first | 3 | 4 | 2920 | 2.6849 | 0 | 0.0460 | 0.4219 |
| L1 | 0.5 | 200 | struct | 2 | 2 | 1768 | 2.2172 | 0 | 0.0460 | 0.4219 |
| L1 | 0.1 | 200 | first | 4 | 4 | 3336 | 2.8201 | 0 | 0.0460 | 0.4219 |
| L1 | 0.1 | 200 | struct | 2 | 2 | 1768 | 2.6606 | 0 | 0.0460 | 0.4219 |
| L2 | 0.5 | 0 | first | 63 | 64 | 49456 | 1.0000 | 0 | 0.0334 | 0.1719 |
| L2 | 0.5 | 0 | struct | 46 | 47 | 36208 | 1.0000 | 0 | 0.0334 | 0.1719 |
| L2 | 0.1 | 0 | first | 68 | 69 | 53504 | 1.0000 | 0 | 0.0334 | 0.1719 |
| L2 | 0.1 | 0 | struct | 49 | 50 | 38416 | 1.0000 | 0 | 0.0334 | 0.1719 |
| L2 | 0.5 | 16 | first | 91 | 92 | 71536 | 0.6913 | 0 | 0.3250 | 2.2969 |
| L2 | 0.5 | 16 | struct | 44 | 45 | 34816 | 1.0400 | 0 | 0.3250 | 2.2969 |
| L2 | 0.1 | 16 | first | 96 | 97 | 75056 | 0.7129 | 0 | 0.3250 | 2.2969 |
| L2 | 0.1 | 16 | struct | 47 | 47 | 36784 | 1.0444 | 0 | 0.3250 | 2.2969 |
| L2 | 0.5 | 64 | first | 96 | 97 | 75312 | 0.6567 | 0 | 0.4871 | 3.2812 |
| L2 | 0.5 | 64 | struct | 36 | 60 | 32944 | 1.0991 | 0 | 0.4871 | 3.2812 |
| L2 | 0.1 | 64 | first | 99 | 123 | 79760 | 0.6708 | 0 | 0.4871 | 3.2812 |
| L2 | 0.1 | 64 | struct | 62 | 63 | 48656 | 0.7895 | 0 | 0.4871 | 3.2812 |
| L2 | 0.5 | 128 | first | 81 | 82 | 61552 | 0.8035 | 0 | 0.6316 | 4.3594 |
| L2 | 0.5 | 128 | struct | 42 | 42 | 32768 | 1.1050 | 0 | 0.6316 | 4.3594 |
| L2 | 0.1 | 128 | first | 83 | 97 | 65696 | 0.8144 | 0 | 0.6316 | 4.3594 |
| L2 | 0.1 | 128 | struct | 43 | 60 | 34048 | 1.1283 | 0 | 0.6316 | 4.3594 |
| L2 | 0.5 | 200 | first | 7 | 7 | 5544 | 8.9206 | 0 | 0.0806 | 0.6250 |
| L2 | 0.5 | 200 | struct | 4 | 4 | 3336 | 10.8537 | 0 | 0.0806 | 0.6250 |
| L2 | 0.1 | 200 | first | 7 | 9 | 6072 | 8.8116 | 0 | 0.0806 | 0.6250 |
| L2 | 0.1 | 200 | struct | 4 | 4 | 3336 | 11.5156 | 0 | 0.0806 | 0.6250 |

## Oracles
- **O1 (containment):** PASS (`O1=True`, 0 violations across all bases, all $\ell$, all 49 swaps, all iterations, both bracket types).
- **O2 (Nystrom property, $\ell \in \{16, 64\}$):** PASS (`O2=True`; max $\lambda_{\max}(\hat{A} - N_0) = 6.232e-10$ vs min tol `2.046e-08`; min $\lambda_{\min}(P^{-1}) = 4.809e-05 > 0$).
- **O3 (exactness at $\ell = 200$ on $A_0 x = v$):** PASS (`O3=True`; L1: `2` iters, rel res `7.102e-11`; L2: `3` iters, rel res `9.903e-12`).
- **O4 (baseline $\ell = 0$ reproduction of #2539):** PASS (`O4=True`; max abs median diff `0` across all 8 `(base, eps)` pairs).

## Claims Classification
- **PROVED:** In exact arithmetic, §338(b) first-order and A1 structured brackets depend only on the iterate $X$ and explicit residual $R = V - A_j X$, so they remain valid for any PCG iterate; $P^{-1}$ from Frangella–Tropp–Udell (2023) eq. (5.3) is SPD.
- **OBSERVED:** On L2 first-order (§338(b)), $\ell = 200$ cuts total column-matvecs from `49456` to `5544` (`8.9206x`, `0.1121` of baseline) at $\varepsilon = 0.5$ and from `53504` to `6072` (`8.8116x`, `0.1135` of baseline) at $\varepsilon = 0.1$. Partial ranks $\ell \in \{16, 64, 128\}$ *increase* L2 first-order total matvecs (ratios `0.6913x`–`0.8035x` at $\varepsilon = 0.5$, `0.7129x`–`0.8144x` at $\varepsilon = 0.1$).
- **CONDITIONAL:** All numerical brackets and oracle checks are executed in IEEE float64 without outward rounding.

## Decision
- **AMORTISED-GO** — smallest qualifying pre-registered rank is $\ell = 200$.
- **Crucial qualification:** $\ell = 200 = k = \operatorname{rank}(N_0)$ is **only the exact low-rank structure** (NOT genuinely partial $\ell < 200$). Every genuinely partial rank $\ell \in \{16, 64, 128\}$ failed to reach $\le 0.5\times$ on L2 (in fact worsened L2 first-order matvecs relative to $\ell = 0$).

## Next Question
Architect src spec for `sensor_swap_bounds(..., precond_rank=ell)` (stacked after #2524), or direct exact low-rank Woodbury / Cholesky base preconditioning at rank $k$ given that partial Nystrom ranks $\ell < k$ did not accelerate L2.
