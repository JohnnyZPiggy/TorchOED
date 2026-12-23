"""Linear-Gaussian SCM covariances and certified intervention allocation (P16 gates §265, §267, §268, §272)."""

import itertools

import torch

from .solvers.interior_point import _interior_maximin


def scm_covariances(B: torch.Tensor, targets: list[tuple[int, ...]],
                    sigma: torch.Tensor, s: float = 1.0) -> list[torch.Tensor]:
    """Full interventional covariances ``Sigma_T = (I - B_T)^-1 D_T (I - B_T)^-T`` (§265 (b), §267)."""
    if (not isinstance(B, torch.Tensor) or B.ndim != 2 or B.shape[0] != B.shape[1] or B.shape[0] < 1
            or B.dtype != torch.float64 or not bool(torch.isfinite(B).all())):
        raise ValueError("B must be a finite square float64 tensor")
    q, dev = B.shape[0], B.device
    if (not isinstance(sigma, torch.Tensor) or sigma.shape != (q,) or sigma.dtype != torch.float64
            or sigma.device != dev or not bool(torch.isfinite(sigma).all()) or bool((sigma <= 0.0).any())):
        raise ValueError("sigma must be a finite positive float64 tensor of shape (q,)")
    if isinstance(s, bool) or not isinstance(s, (int, float)) or s != s or s == float("inf") or s <= 0.0:
        raise ValueError("s must be a finite positive float")
    if not isinstance(targets, list) or len(targets) < 1:
        raise ValueError("targets must be a non-empty list of tuples of node indices")
    eye, s2, out = torch.eye(q, dtype=torch.float64, device=dev), float(s) ** 2, []
    for T in targets:
        if any(isinstance(k, bool) or not isinstance(k, int) or k < 0 or k >= q for k in T):
            raise ValueError(f"invalid target tuple {T}")
        B_t, var = B.clone(), sigma.square().clone()
        if T:
            idx = list(T)
            B_t[idx], var[idx] = 0.0, s2
        inv = torch.linalg.solve(eye - B_t, eye)
        cov = (inv * var[None, :]) @ inv.T
        out.append(0.5 * (cov + cov.T))
    return out


def scm_parent_covariances(B: torch.Tensor, parents: torch.Tensor, targets: list[tuple[int, ...]],
                           sigma: torch.Tensor, s: float = 1.0) -> list[list[torch.Tensor]]:
    """Interventional parent-vector covariances ``C[t][j] = Sigma_T[pa(j), pa(j)]`` (P16 gate §265 (b))."""
    covs = scm_covariances(B, targets, sigma, s=s)
    q, dev = B.shape[0], B.device
    if not isinstance(parents, torch.Tensor) or parents.shape != (q, q) or parents.dtype != torch.bool or parents.device != dev:
        raise ValueError("parents must be a bool tensor matching B's shape and device")
    if float(torch.linalg.matrix_power(parents.to(torch.float64), q).abs().max().item()) != 0.0:
        raise ValueError("parents adjacency must be acyclic")
    if bool((B[~parents] != 0.0).any()):
        raise ValueError("B must be zero where parents is False")
    pa_idx = [torch.nonzero(parents[j], as_tuple=False).flatten() for j in range(q)]
    return [[cov[pa][:, pa] for pa in pa_idx] for cov in covs]


def _build_node_blocks(moments: list[list[torch.Tensor]], targets: list[tuple[int, ...]],
                       n: int, sigma: torch.Tensor) -> tuple[list[torch.Tensor], int]:
    dev, blocks, total_p = sigma.device, [], 0
    for j in range(sigma.shape[0]):
        pj = int(moments[0][j].shape[0])
        total_p += pj
        if pj == 0:
            continue
        scale = float(n) / float(sigma[j].item() ** 2)
        blocks.append(torch.stack([
            torch.zeros((pj, pj), dtype=torch.float64, device=dev) if j in T else scale * moments[t][j]
            for t, T in enumerate(targets)
        ], dim=0))
    return blocks, total_p


def _eval_allocation(xi: torch.Tensor, blocks: list[torch.Tensor], inv_tau2: float) -> tuple[float, torch.Tensor, float]:
    dev, psi, g = xi.device, 0.0, torch.zeros(xi.shape[0], dtype=torch.float64, device=xi.device)
    for A_j in blocks:
        H_j = inv_tau2 * torch.eye(A_j.shape[-1], dtype=torch.float64, device=dev) + torch.tensordot(xi, A_j, dims=([0], [0]))
        L_j = torch.linalg.cholesky(0.5 * (H_j + H_j.T))
        psi += float((2.0 * L_j.diagonal().log().sum()).item())
        g = g + torch.cholesky_solve(A_j, L_j.unsqueeze(0)).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    return psi, g, float(g.max().item()) - float((xi * g).sum().item())


def _away_step_fw(K: int, dev: torch.device, eval_fn, line_deriv_fn, tol: float,
                  max_iter: int) -> tuple[torch.Tensor, float, torch.Tensor, float, int]:
    xi = torch.full((K,), 1.0 / K, dtype=torch.float64, device=dev)
    val, g = eval_fn(xi)
    gap, iters = float(g.max().item()) - float((xi * g).sum().item()), 0
    for it in range(1, max_iter + 1):
        if gap <= tol:
            break
        iters, c = it, float((xi * g).sum().item())
        s_idx = int(torch.argmax(g).item())
        supp = torch.nonzero(xi > 0.0, as_tuple=False).flatten()
        a_idx = int(supp[int(torch.argmin(g[supp]).item())].item())
        if float(g[s_idx].item()) - c >= c - float(g[a_idx].item()) or float(xi[a_idx].item()) >= 1.0 - 1e-15:
            d, t_max, is_away = -xi, 1.0, False
            d[s_idx] += 1.0
        else:
            w_a = float(xi[a_idx].item())
            d, t_max, is_away = xi.clone(), w_a / (1.0 - w_a), True
            d[a_idx] -= 1.0
        dphi = line_deriv_fn(xi, d)
        if dphi(t_max) >= 0.0:
            step = t_max
        else:
            lo, hi = 0.0, t_max
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if dphi(mid) > 0.0 else (lo, mid)
            step = 0.5 * (lo + hi)
        xi = (xi + step * d).clamp_min(0.0)
        if is_away and step == t_max:
            xi[a_idx] = 0.0
        xi = xi / xi.sum()
        val, g = eval_fn(xi)
        gap = float(g.max().item()) - float((xi * g).sum().item())
    return xi, val, g, gap, iters


def intervention_allocation(moments: list[list[torch.Tensor]], targets: list[tuple[int, ...]], n: int,
                            sigma: torch.Tensor, tau: float = 1.0, *, tol: float = 1e-10,
                            max_iter: int = 10_000) -> dict[str, torch.Tensor | float | int | bool]:
    """Certified approximate intervention allocation via away-step Frank-Wolfe (P16 gate §265 (c)).

    The duality gap certifies the continuous Jensen surrogate ``U_2`` (not the exact EIG and not an integer allocation).
    """
    if (not isinstance(targets, list) or len(targets) < 1 or not isinstance(moments, list) or len(moments) != len(targets)
            or not isinstance(sigma, torch.Tensor) or sigma.ndim != 1 or sigma.shape[0] < 1 or sigma.dtype != torch.float64
            or not bool(torch.isfinite(sigma).all()) or bool((sigma <= 0.0).any())
            or isinstance(n, bool) or not isinstance(n, int) or n < 1
            or isinstance(tau, bool) or not isinstance(tau, (int, float)) or tau != tau or tau == float("inf") or tau <= 0.0
            or isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol != tol or tol == float("inf") or tol < 0.0
            or isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 0):
        raise ValueError("invalid moments, targets, n, sigma, tau, tol, or max_iter")

    K, dev, inv_tau2 = len(targets), sigma.device, 1.0 / (float(tau) ** 2)
    blocks, total_p = _build_node_blocks(moments, targets, n, sigma)

    def _eval(xi: torch.Tensor) -> tuple[float, torch.Tensor]:
        psi, g, _ = _eval_allocation(xi, blocks, inv_tau2)
        return psi, g

    def _line(xi: torch.Tensor, d: torch.Tensor):
        H0 = [inv_tau2 * torch.eye(A_j.shape[-1], dtype=torch.float64, device=dev) + torch.tensordot(xi, A_j, dims=([0], [0])) for A_j in blocks]
        D_mats = [torch.tensordot(d, A_j, dims=([0], [0])) for A_j in blocks]
        return lambda t: sum(
            float(torch.cholesky_solve(D_j, torch.linalg.cholesky(0.5 * ((H_j + t * D_j) + (H_j + t * D_j).T))).diagonal().sum().item())
            for H_j, D_j in zip(H0, D_mats)
        )

    xi, psi, g, gap, iters = _away_step_fw(K, dev, _eval, _line, tol, max_iter)
    surrogate_eig = 0.5 * psi + 0.5 * total_p * float(sigma.new_tensor(float(tau) ** 2).log().item())
    return {"weights": xi, "value": float(psi), "gap": float(gap), "sensitivities": g,
            "surrogate_eig": float(surrogate_eig), "iterations": iters, "converged": bool(gap <= tol)}


def _pairwise_divergences(covs: list[list[torch.Tensor]], alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    S = torch.stack([torch.stack(row, dim=0) for row in covs], dim=0)
    K, T, q = S.shape[0], S.shape[1], S.shape[2]
    L = torch.linalg.cholesky(S)
    ld = 2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
    tr = torch.cholesky_solve(S[:, None], L[None, :].expand(K, K, T, q, q)).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    kl_t = (0.5 * (tr - q + ld[None, :, :] - ld[:, None, :])).clamp_min(0.0)
    mix = (1.0 - alpha) * S[None, :] + alpha * S[:, None]
    ld_mix = 2.0 * torch.linalg.cholesky(0.5 * (mix + mix.transpose(-1, -2))).diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
    c_t = (0.5 * (ld_mix - alpha * ld[:, None, :] - (1.0 - alpha) * ld[None, :, :])).clamp_min(0.0)
    diag = torch.eye(K, dtype=torch.bool, device=S.device)
    kl_t[diag], c_t[diag] = 0.0, 0.0
    return kl_t, c_t


def _concave_relaxation_upper(f_grad, T: int, N: float, dtype: torch.dtype, device: torch.device,
                              iters: int = 200) -> float:
    x = torch.full((T,), N / T, dtype=dtype, device=device)
    best = float("inf")
    for t in range(iters):
        val, g = f_grad(x)
        j = int(g.argmax().item())
        cert = float(val) + N * float(g[j].item()) - float((x * g).sum().item())
        if cert < best:
            best = cert
        gamma = 2.0 / (t + 2.0)
        x = (1.0 - gamma) * x
        x[j] = x[j] + gamma * N
    return best


def graph_information_bounds(covs: list[list[torch.Tensor]], prior: torch.Tensor, counts: torch.Tensor, *,
                             alpha: float = 0.5) -> dict[str, torch.Tensor]:
    """Pairwise-divergence bounds on I(G; D) (P16 gates §267 (a), §296 (a)–(d), §305).

    ``guarantee`` holds only when ``counts`` maximise ``L_pi`` over integer allocations with the same total.
    ``global_upper`` (§305) bounds max_n I(n) over all integer allocations with total ``counts.sum()``;
    ``global_ratio`` is the certified regret ratio of ``counts``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    kl_t, c_t = _pairwise_divergences(covs, alpha)
    kl = torch.einsum("klt,t->kl", kl_t, counts)
    chernoff = torch.einsum("klt,t->kl", c_t, counts)
    log_pi = prior.log()
    lower = -(prior * torch.logsumexp(-chernoff + log_pi[None, :], dim=1)).sum()
    upper = -(prior * torch.logsumexp(-kl + log_pi[None, :], dim=1)).sum()
    c_b_t = c_t if alpha == 0.5 else _pairwise_divergences(covs, 0.5)[1]
    c_b = chernoff if alpha == 0.5 else torch.einsum("klt,t->kl", c_b_t, counts)
    rho = torch.exp(-c_b).clone()
    rho.fill_diagonal_(1.0)
    H = -(prior * torch.where(prior > 0.0, log_pi, prior.new_zeros(()))).sum()
    if float(H.item()) <= 0.0:
        zero, one = prior.new_tensor(0.0), prior.new_tensor(1.0)
        return {"lower": lower, "upper": upper, "kl": kl, "chernoff": chernoff,
                "upper_bhattacharyya": zero, "ratio_certificate": one, "guarantee": one,
                "global_upper": zero, "global_ratio": one}
    w2 = prior[:, None] * prior[None, :]
    s = (w2 * (1.0 - rho)).sum().clamp(0.0, 1.0)
    L_pi = lower if alpha == 0.5 else -(prior * torch.logsumexp(-c_b + log_pi[None, :], dim=1)).sum()
    N_tot, T_menu = float(counts.sum().item()), kl_t.shape[2]

    def _f_grad(x: torch.Tensor) -> tuple[float, torch.Tensor]:
        z = log_pi[None, :] - torch.einsum("klt,t->kl", kl_t, x)
        val = -(prior * torch.logsumexp(z, dim=1)).sum().item()
        g = torch.einsum("k,kl,klt->t", prior, torch.softmax(z, dim=1), kl_t)
        return val, g

    C_F = prior.new_tensor(_concave_relaxation_upper(_f_grad, T_menu, N_tot, prior.dtype, prior.device))
    M = 1.0 / prior[prior > 0.0].min()
    if not bool(torch.isfinite(M * M.log())):
        upper_bhat = torch.where(s > 0.0, H, prior.new_zeros(()))
        ratio_cert, guarantee = L_pi / H, prior.new_zeros(())
        global_upper = torch.minimum(H, C_F)
        global_ratio = torch.where(global_upper > 0.0, L_pi / global_upper, prior.new_tensor(1.0))
    else:
        B = 2.0 * (M * M.log() - M + 1.0) / ((1.0 + M.rsqrt()) * (M.sqrt() - 1.0).square())
        upper_bhat = torch.minimum(H, torch.minimum(torch.log1p(2.0 * M * s), B * s))
        rho_min = torch.exp(-c_b_t.max(dim=2).values).clone()
        rho_min.fill_diagonal_(1.0)
        s_max = (w2 * (1.0 - rho_min.pow(counts.sum()))).sum().clamp(0.0, 1.0)
        u_max = torch.minimum(H, torch.minimum(torch.log1p(2.0 * M * s_max), B * s_max))
        ratio_cert = torch.maximum(L_pi / H, torch.where(u_max > 0.0, L_pi / u_max, prior.new_tensor(1.0)))
        guarantee = torch.maximum(0.5 / M, 1.0 / B)

        def _s_grad(x: torch.Tensor) -> tuple[float, torch.Tensor]:
            e = torch.exp(-torch.einsum("klt,t->kl", c_b_t, x))
            val = (w2 * (1.0 - e)).sum().item()
            g = torch.einsum("kl,kl,klt->t", w2, e, c_b_t)
            return val, g

        C_s = prior.new_tensor(_concave_relaxation_upper(_s_grad, T_menu, N_tot, prior.dtype, prior.device))
        s_bar = torch.minimum(C_s, s_max)
        global_upper = torch.minimum(
            torch.minimum(H, torch.minimum(torch.log1p(2.0 * M * s_bar), B * s_bar)),
            torch.minimum(C_F, u_max),
        )
        global_ratio = torch.where(global_upper > 0.0, L_pi / global_upper, prior.new_tensor(1.0))
    return {"lower": lower, "upper": upper, "kl": kl, "chernoff": chernoff,
            "upper_bhattacharyya": upper_bhat, "ratio_certificate": ratio_cert, "guarantee": guarantee,
            "global_upper": global_upper, "global_ratio": global_ratio}


def graph_allocation(covs: list[list[torch.Tensor]], prior: torch.Tensor, n: float, *, tol: float = 1e-10,
                     max_iter: int = 10_000) -> dict[str, torch.Tensor | float | int | bool]:
    """Certified allocation maximising the Bhattacharyya lower bound L(xi) (P16 gate §267 (b)).

    The gap certifies the continuous lower-bound surrogate L(xi) only, not the true I(G; D) and not integer counts.
    """
    kl_t, c_t = _pairwise_divergences(covs, 0.5)
    log_pi, T, dev = prior.log(), c_t.shape[2], prior.device

    def _eval(xi: torch.Tensor) -> tuple[float, torch.Tensor]:
        z = -n * torch.einsum("klt,t->kl", c_t, xi) + log_pi[None, :]
        val = -(prior * torch.logsumexp(z, dim=1)).sum().item()
        R = torch.softmax(z, dim=1)
        g = n * torch.einsum("k,kl,klt->t", prior, R, c_t)
        return val, g

    def _line(xi: torch.Tensor, d: torch.Tensor):
        z0 = -n * torch.einsum("klt,t->kl", c_t, xi) + log_pi[None, :]
        dz = -n * torch.einsum("klt,t->kl", c_t, d)
        return lambda t: -(prior * (torch.softmax(z0 + t * dz, dim=1) * dz).sum(dim=1)).sum().item()

    xi, lower, g, gap, iters = _away_step_fw(T, dev, _eval, _line, tol, max_iter)
    upper = -(prior * torch.logsumexp(-n * torch.einsum("klt,t->kl", kl_t, xi) + log_pi[None, :], dim=1)).sum().item()
    return {"weights": xi, "lower": float(lower), "upper": float(upper), "gap": float(gap),
            "sensitivities": g, "iterations": iters, "converged": bool(gap <= tol)}


def total_effect_gradient(B: torch.Tensor, parents: torch.Tensor, source: int,
                          target: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Total effect ``theta = [(I - B)^-1]_{target, source}`` and edge gradients ``c[b]`` (P16 gate §268 (c))."""
    q = B.shape[0]
    eye = torch.eye(q, dtype=torch.float64, device=B.device)
    R = torch.linalg.solve(eye - B, eye)
    c_list = [R[target, b] * R[torch.nonzero(parents[b], as_tuple=False).flatten(), source] for b in range(q)]
    return R[target, source], c_list


def _eval_effect(xi: torch.Tensor, blocks: list[torch.Tensor], active_Q: list[torch.Tensor],
                 inv_tau2: float) -> tuple[float, torch.Tensor, float]:
    dev, v, b = xi.device, 0.0, torch.zeros(xi.shape[0], dtype=torch.float64, device=xi.device)
    for A_j, Q_j in zip(blocks, active_Q):
        H_j = inv_tau2 * torch.eye(A_j.shape[-1], dtype=torch.float64, device=dev) + torch.tensordot(xi, A_j, dims=([0], [0]))
        L_j = torch.linalg.cholesky(0.5 * (H_j + H_j.T))
        W_j = torch.cholesky_solve(Q_j, L_j)
        v += float(W_j.diagonal().sum().item())
        S_j = torch.cholesky_solve(W_j.T, L_j)
        b = b + torch.einsum("ab,tba->t", S_j, A_j)
    return v, b, float(b.max().item()) - float((xi * b).sum().item())


def effect_allocation(moments: list[list[torch.Tensor]], targets: list[tuple[int, ...]], n: int,
                      sigma: torch.Tensor, Q: list[torch.Tensor], tau: float = 1.0, *, tol: float = 1e-10,
                      max_iter: int = 10_000) -> dict[str, torch.Tensor | float | int | bool]:
    """Certified allocation minimising target-effect surrogate variance v(xi) (P16 gate §268 (a)-(c)).

    Exact surrogate variance for a linear functional, first-order variance for a path product, not a certificate
    of the true posterior variance, and not integer counts.
    """
    if all(q_j.numel() == 0 or float(q_j.abs().max().item()) == 0.0 for q_j in Q):
        raise ValueError("degenerate linearization")
    K, dev, inv_tau2 = len(targets), sigma.device, 1.0 / (float(tau) ** 2)
    blocks, _ = _build_node_blocks(moments, targets, n, sigma)
    active_Q = [Q[j] for j in range(sigma.shape[0]) if int(moments[0][j].shape[0]) > 0]

    def _eval(xi: torch.Tensor) -> tuple[float, torch.Tensor]:
        v, b, _ = _eval_effect(xi, blocks, active_Q, inv_tau2)
        return -v, b

    def _line(xi: torch.Tensor, d: torch.Tensor):
        H0 = [inv_tau2 * torch.eye(A_j.shape[-1], dtype=torch.float64, device=dev) + torch.tensordot(xi, A_j, dims=([0], [0])) for A_j in blocks]
        D_mats = [torch.tensordot(d, A_j, dims=([0], [0])) for A_j in blocks]
        def _dphi(t: float) -> float:
            s = 0.0
            for H_j, D_j, Q_j in zip(H0, D_mats, active_Q):
                Ht = H_j + t * D_j
                L_j = torch.linalg.cholesky(0.5 * (Ht + Ht.T))
                S_j = torch.cholesky_solve(torch.cholesky_solve(Q_j, L_j).T, L_j)
                s += float((S_j * D_j).sum().item())
            return s
        return _dphi

    xi, neg_v, b, gap, iters = _away_step_fw(K, dev, _eval, _line, tol, max_iter)
    return {"weights": xi, "value": float(-neg_v), "gap": float(gap), "sensitivities": b,
            "iterations": iters, "converged": bool(gap <= tol)}


def robust_effect_allocation(scenarios: list[tuple[list[list[torch.Tensor]], list[torch.Tensor]]],
                             targets: list[tuple[int, ...]], n: int, sigma: torch.Tensor, tau: float = 1.0, *,
                             tol: float = 1e-6, max_iter: int = 200) -> dict[str, torch.Tensor | float | int | bool]:
    """Worst-case causal-effect allocation over finite parameter scenarios (P16 gate §272 (a)-(b)).

    Finite scenarios only; float64 without outward rounding. Early stops return the best iterate with valid bounds.
    """
    kept = [(m, c) for m, c in scenarios if not all(cj.numel() == 0 or float(cj.abs().max().item()) == 0.0 for cj in c)]
    if not kept:
        raise ValueError("degenerate linearization")
    dev, K, q, inv_tau2 = sigma.device, len(targets), sigma.shape[0], 1.0 / (float(tau) ** 2)
    s_data, v_hi_l, v_lo_l = [], [], []
    for moments, c in kept:
        Q_s = [torch.outer(cj, cj) if cj.numel() > 0 else torch.zeros((0, 0), dtype=torch.float64, device=dev) for cj in c]
        loc = effect_allocation(moments, targets, n, sigma, Q_s, tau=tau, tol=1e-10)
        v_hi_l.append(float(loc["value"]))
        v_lo_l.append(float(loc["value"]) - float(loc["gap"]))
        s_data.append((_build_node_blocks(moments, targets, n, sigma)[0], [c[j] for j in range(q) if int(moments[0][j].shape[0]) > 0]))
    L = len(kept)
    v_hi, v_lo = torch.tensor(v_hi_l, dtype=torch.float64, device=dev), torch.tensor(v_lo_l, dtype=torch.float64, device=dev)

    def _eval_one(xi: torch.Tensor, blocks_s: list[torch.Tensor], active_c: list[torch.Tensor], need_h: bool):
        v_s, b_s = 0.0, torch.zeros(K, dtype=torch.float64, device=dev)
        h_s = torch.zeros((K, K), dtype=torch.float64, device=dev) if need_h else None
        for A_j, c_j in zip(blocks_s, active_c):
            H_j = inv_tau2 * torch.eye(A_j.shape[-1], dtype=torch.float64, device=dev) + torch.tensordot(xi, A_j, dims=([0], [0]))
            L_j, info = torch.linalg.cholesky_ex(0.5 * (H_j + H_j.T))
            if int(info.item()) != 0:
                return None
            y_j = torch.linalg.solve_triangular(L_j, c_j.unsqueeze(-1), upper=False).squeeze(-1)
            x_j = torch.linalg.solve_triangular(L_j.T, y_j.unsqueeze(-1), upper=True).squeeze(-1)
            v_s += float((y_j @ y_j).item())
            Ax_j = torch.einsum("tab,b->ta", A_j, x_j)
            b_s = b_s + (Ax_j @ x_j)
            if need_h:
                Z_j = torch.linalg.solve_triangular(L_j, Ax_j.T, upper=False)
                h_s = h_s + 2.0 * (Z_j.T @ Z_j)
        return v_s, b_s, h_s

    def _oracle(w_cur: torch.Tensor, lam_cur: torch.Tensor):
        phi, g, H = torch.empty(L, dtype=torch.float64, device=dev), torch.empty((L, K), dtype=torch.float64, device=dev), torch.zeros((K, K), dtype=torch.float64, device=dev)
        for s, (blocks_s, active_c) in enumerate(s_data):
            out = _eval_one(w_cur, blocks_s, active_c, True)
            if out is None:
                return None
            phi[s], g[s] = -out[0] / v_hi[s], out[1] / v_hi[s]
            H = H + (lam_cur[s] / v_hi[s]) * out[2]
        return phi, g, 0.5 * (H + H.T)

    def _eval(wn: torch.Tensor, ln: torch.Tensor, _it: int):
        v_vals, b_mat = torch.empty(L, dtype=torch.float64, device=dev), torch.empty((L, K), dtype=torch.float64, device=dev)
        for s, (blocks_s, active_c) in enumerate(s_data):
            v_vals[s], b_mat[s], _ = _eval_one(wn, blocks_s, active_c, False)
        U, b_bar = float((v_vals / v_lo).max().item()), (ln / v_hi) @ b_mat
        low = float(((ln * v_vals / v_hi).sum() + (wn @ b_bar) - b_bar.max()).item())
        gap = U - low
        return -gap / U, gap <= tol * U, {"weights": wn.clone(), "ratio": U, "lower": low, "gap": gap,
                                          "multipliers": ln.clone(), "values": v_vals.clone(), "optimal_values": v_hi.clone()}

    best, iters, reason = _interior_maximin(L, K, dtype=torch.float64, device=dev, oracle=_oracle, evaluate=_eval, max_iter=max_iter)
    best["iterations"], best["converged"] = iters, reason == "certified"
    return best


def _dag_paths(parents: torch.Tensor, source: int, target: int) -> tuple[list[dict[int, int]], list[dict[int, int]]]:
    q = int(parents.shape[0])
    children = [torch.nonzero(parents[:, a], as_tuple=False).flatten().tolist() for a in range(q)]
    pa_pos = [{a: i for i, a in enumerate(torch.nonzero(parents[b], as_tuple=False).flatten().tolist())} for b in range(q)]
    paths, stack = [], [(source, {})]
    while stack:
        node, edges = stack.pop()
        if node == target:
            paths.append(edges)
        else:
            stack.extend((nxt, {**edges, nxt: node}) for nxt in children[node])
    return paths, pa_pos


def effect_posterior(means: list[torch.Tensor], covariances: list[torch.Tensor], parents: torch.Tensor,
                     source: int, target: int) -> dict[str, float]:
    """Exact posterior mean and variance of a total causal effect in a linear-Gaussian DAG (§272 (d)).

    Exact for the linear-Gaussian model with known DAG and noise variances sigma; float64, not outward-rounded.
    """
    if source == target:
        raise ValueError("source and target must differ")
    paths, pa_pos = _dag_paths(parents, source, target)
    if not paths:
        return {"mean": 0.0, "variance": 0.0}
    mean = sum(torch.tensor([float(means[b][pa_pos[b][a]].item()) for b, a in p.items()], dtype=torch.float64).prod().item() for p in paths)
    e2 = 0.0
    for p in paths:
        for r in paths:
            prod = 1.0
            for b in set(p) | set(r):
                if b in p and b in r:
                    ia, id_ = pa_pos[b][p[b]], pa_pos[b][r[b]]
                    prod *= float(means[b][ia].item()) * float(means[b][id_].item()) + float(covariances[b][ia, id_].item())
                else:
                    prod *= float(means[b][pa_pos[b][p[b] if b in p else r[b]]].item())
            e2 += prod
    return {"mean": float(mean), "variance": float(e2 - mean * mean)}


def nig_node_posterior(Phi: torch.Tensor, y: torch.Tensor, a: float, b: float,
                       tau: float = 1.0) -> dict[str, torch.Tensor | float | None]:
    """Normal-inverse-gamma node posterior for unknown noise variance (P16 gate §279 (a)-(d)).

    Prior: s_j ~ IG(a, b), w_j | s_j ~ N(0, s_j tau^2 I). Returns precision H, mean, shape A_j,
    scale B_j, and posterior covariance B_j/(A_j - 1) H^{-1} (or None when shape <= 1, where the
    covariance does not exist). Per-node mean/covariance pass unchanged into effect_posterior (§279 (b)).
    For any effect with finite variance, E[theta] +- sqrt(Var[theta] / delta) is a Bayesian Chebyshev
    interval with posterior probability >= 1 - delta (§279 (c)). For leading-order allocation with
    unknown noise, call effect_allocation(..., sigma=torch.ones(q), Q=[s_j c_j c_j^T]) using planning
    variances s_j, e.g. scale / (shape - 1) from a pilot (§279 (d)).
    """
    if Phi.ndim != 2 or Phi.dtype != torch.float64 or Phi.shape[1] < 1:
        raise ValueError("Phi must be float64 with shape (N, p) and p >= 1")
    if y.ndim != 1 or y.dtype != torch.float64 or y.shape[0] != Phi.shape[0]:
        raise ValueError("y must be float64 with shape (N,) matching Phi")
    if a <= 0.0 or b <= 0.0 or tau <= 0.0:
        raise ValueError("a, b, and tau must be positive")
    N, p = int(Phi.shape[0]), int(Phi.shape[1])
    inv_tau2 = 1.0 / (float(tau) ** 2)
    eye = torch.eye(p, dtype=torch.float64, device=Phi.device)
    H = inv_tau2 * eye + Phi.T @ Phi
    L = torch.linalg.cholesky(0.5 * (H + H.T))
    mean = torch.cholesky_solve((Phi.T @ y).unsqueeze(-1), L).squeeze(-1)
    shape = float(a) + 0.5 * N
    resid = y - Phi @ mean
    scale = float(b) + 0.5 * float((resid @ resid + inv_tau2 * (mean @ mean)).item())
    cov = (scale / (shape - 1.0)) * torch.cholesky_solve(eye, L) if shape > 1.0 else None
    return {"mean": mean, "precision": H, "shape": shape, "scale": scale, "covariance": cov}


def _topo_order(parents: torch.Tensor) -> tuple[list[list[int]], list[int]]:
    q = int(parents.shape[0])
    pa_idx = [torch.nonzero(parents[j], as_tuple=False).flatten().tolist() for j in range(q)]
    children = [torch.nonzero(parents[:, j], as_tuple=False).flatten().tolist() for j in range(q)]
    indeg, topo, ready = [len(p) for p in pa_idx], [], [j for j in range(q) if not pa_idx[j]]
    while ready:
        u = ready.pop(0)
        topo.append(u)
        for v in children[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return pa_idx, topo


def effect_bayes_risk(
    parents: torch.Tensor, sigma: torch.Tensor, tau: float, targets: list[tuple[int, ...]],
    counts: torch.Tensor, source: int, target: int, *, kappa: float = 1.0,
    draws: int = 10_000, generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Monte Carlo Rao-Blackwellized Bayes risk E[Var(theta | D)] of a nonadaptive allocation (§280 (a))."""
    if parents.dtype != torch.bool or parents.ndim != 2 or parents.shape[0] != parents.shape[1]:
        raise ValueError("parents must be a bool (q, q) tensor")
    q, dev = int(parents.shape[0]), sigma.device
    if (sigma.dtype != torch.float64 or sigma.shape != (q,) or bool((sigma <= 0.0).any())
            or counts.ndim != 1 or counts.shape[0] != len(targets) or counts.is_floating_point()
            or counts.dtype == torch.bool or bool((counts < 0).any())
            or tau <= 0.0 or kappa <= 0.0 or draws < 2 or source == target):
        raise ValueError("invalid effect_bayes_risk inputs")
    pa_idx, topo = _topo_order(parents)
    paths, pa_pos = _dag_paths(parents, source, target)
    if not paths:
        return {"value": 0.0, "se": 0.0}
    cnts = [int(c) for c in counts.tolist()]
    N, targeted, pos = sum(cnts), torch.zeros((sum(cnts), q), dtype=torch.bool, device=dev), 0
    for c, T in zip(cnts, targets):
        if c > 0 and T:
            targeted[pos:pos + c, list(T)] = True
        pos += c
    inv_tau2, tau2 = 1.0 / (float(tau) ** 2), float(tau) ** 2
    obs_idx = [torch.nonzero(~targeted[:, j], as_tuple=False).flatten() for j in range(q)]
    tgt_idx = [torch.nonzero(targeted[:, j], as_tuple=False).flatten() for j in range(q)]
    eyes = [torch.eye(len(p), dtype=torch.float64, device=dev) for p in pa_idx]
    vars_chunks = []
    for start in range(0, draws, 20_000):
        B = min(20_000, draws - start)
        W = [torch.randn((B, len(p)), dtype=torch.float64, device=dev, generator=generator) * float(tau) if p else None for p in pa_idx]
        X = torch.empty((B, N, q), dtype=torch.float64, device=dev) if N > 0 else None
        if N > 0:
            for j in topo:
                oj, tj = obs_idx[j], tgt_idx[j]
                if oj.numel() > 0:
                    val = torch.randn((B, oj.numel()), dtype=torch.float64, device=dev, generator=generator) * float(sigma[j].item())
                    X[:, oj, j] = val + (X[:, oj][:, :, pa_idx[j]] * W[j][:, None, :]).sum(dim=-1) if pa_idx[j] else val
                if tj.numel() > 0:
                    X[:, tj, j] = torch.randn((B, tj.numel()), dtype=torch.float64, device=dev, generator=generator) * float(kappa)
        means, covs = [None] * q, [None] * q
        for j in range(q):
            pj, oj = len(pa_idx[j]), obs_idx[j]
            if pj == 0:
                continue
            if oj.numel() == 0:
                means[j], covs[j] = torch.zeros((B, pj), dtype=torch.float64, device=dev), tau2 * eyes[j].unsqueeze(0).expand(B, pj, pj)
            else:
                Phi, y, inv_s2 = X[:, oj][:, :, pa_idx[j]], X[:, oj, j], 1.0 / float(sigma[j].item() ** 2)
                H = inv_tau2 * eyes[j].unsqueeze(0) + inv_s2 * (Phi.mT @ Phi)
                L = torch.linalg.cholesky(0.5 * (H + H.mT))
                covs[j], means[j] = torch.cholesky_inverse(L), torch.cholesky_solve(inv_s2 * (Phi.mT @ y.unsqueeze(-1)), L).squeeze(-1)
        mean_b = sum(torch.stack([means[b][:, pa_pos[b][a]] for b, a in p.items()]).prod(0) for p in paths)
        e2_b = sum(torch.stack([
            means[b][:, pa_pos[b][p[b]]] * means[b][:, pa_pos[b][r[b]]] + covs[b][:, pa_pos[b][p[b]], pa_pos[b][r[b]]]
            if b in p and b in r else means[b][:, pa_pos[b][p[b] if b in p else r[b]]]
            for b in set(p) | set(r)
        ]).prod(0) for p in paths for r in paths)
        vars_chunks.append(e2_b - mean_b * mean_b)
    all_v = torch.cat(vars_chunks)
    return {"value": float(all_v.mean().item()), "se": float(all_v.std(unbiased=True).item() / (draws ** 0.5))}


def bayes_risk_allocation(
    parents: torch.Tensor, sigma: torch.Tensor, tau: float, targets: list[tuple[int, ...]],
    budget: int, source: int, target: int, *, kappa: float = 1.0,
    draws: int = 2_000, step: int = 1, seed: int = 0,
) -> dict[str, torch.Tensor | float | list[float]]:
    """Greedy nonadaptive allocation minimizing Monte Carlo Bayes risk E[Var(theta | D)] (§280 (a)-(b)).

    By §280 (b), R(n) is nonincreasing but neither sub- nor supermodular, so the greedy result carries
    no optimality certificate. Values are Monte Carlo estimates with standard errors; the §280 (c)
    Poisson relaxation is not implemented.
    """
    if budget < 0 or step < 1:
        raise ValueError("budget must be >= 0 and step >= 1")
    counts, path, best_est = torch.zeros(len(targets), dtype=torch.long, device=sigma.device), [], None
    for rnd, inc in enumerate([step] * (budget // step) + ([budget % step] if budget % step else [])):
        best_t, best_est = 0, {"value": float("inf"), "se": 0.0}
        for t_i in range(len(targets)):
            trial = counts.clone()
            trial[t_i] += inc
            est = effect_bayes_risk(parents, sigma, tau, targets, trial, source, target, kappa=kappa, draws=draws,
                                    generator=torch.Generator(device=sigma.device).manual_seed(seed + rnd))
            if est["value"] < best_est["value"]:
                best_t, best_est = t_i, est
        counts[best_t] += inc
        path.append(best_est["value"])
    if best_est is None:
        best_est = effect_bayes_risk(parents, sigma, tau, targets, counts, source, target, kappa=kappa, draws=draws,
                                     generator=torch.Generator(device=sigma.device).manual_seed(seed))
    return {"counts": counts, "value": best_est["value"], "se": best_est["se"], "path": path}


def effect_risk_moments(
    parents: torch.Tensor, sigma: torch.Tensor, tau: float, targets: list[tuple[int, ...]],
    source: int, target: int, *, kappa: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Exact prior path moments A_j and B_{j,T} for the causal Bayes-risk lower bound (§282 (b))."""
    if (parents.dtype != torch.bool or parents.ndim != 2 or parents.shape[0] != parents.shape[1]
            or sigma.dtype != torch.float64 or sigma.shape != (parents.shape[0],)
            or bool((sigma <= 0.0).any()) or tau <= 0.0 or kappa <= 0.0 or source == target):
        raise ValueError("invalid effect_risk_moments inputs")
    q, dev = int(parents.shape[0]), sigma.device
    A, B = torch.zeros(q, dtype=torch.float64, device=dev), torch.zeros((q, len(targets)), dtype=torch.float64, device=dev)
    paths, _ = _dag_paths(parents, source, target)
    if not paths:
        return {"A": A, "B": B}
    pa_idx, topo = _topo_order(parents)
    eid = {(u, v): i for i, (u, v) in enumerate((u, v) for v in range(q) for u in pa_idx[v])}
    E, tau2 = len(eid), float(tau) ** 2
    mu = torch.tensor([1.0, 0.0, tau2, 0.0, 3.0 * tau2 * tau2], dtype=torch.float64, device=dev)
    eye_E = torch.eye(E, dtype=torch.long, device=dev)
    pvecs = [torch.tensor([1 if p.get(v) == u else 0 for (u, v) in eid], dtype=torch.long, device=dev) for p in paths]
    D = {(j, u): torch.stack([pv - eye_E[eid[(u, j)]] for p, pv in zip(paths, pvecs) if p.get(j) == u])
         for j in range(q) for u in pa_idx[j] if any(p.get(j) == u for p in paths)}
    for (j, _), du in D.items():
        A[j] += (tau2 ** du.sum(dim=-1).to(torch.float64)).sum()
    active, s2, k2 = [j for j in range(q) if A[j].item() > 0.0], sigma * sigma, float(kappa) ** 2
    for t_i, T in enumerate(targets):
        T_set = set(T)
        H: list[list[torch.Tensor | None]] = [[None] * q for _ in range(q)]
        for s in range(q):
            H[s][s] = torch.zeros((1, E), dtype=torch.long, device=dev)
            for u in topo:
                if u != s and u not in T_set:
                    parts = [H[s][v] + eye_E[eid[(v, u)]] for v in pa_idx[u] if H[s][v] is not None]
                    H[s][u] = torch.cat(parts, dim=0) if parts else None
        for j in active:
            if j in T_set:
                continue
            acc = 0.0
            for s in range(q):
                pairs = [(D[(j, u)][:, None, :] + H[s][u][None, :, :]).reshape(-1, E)
                         for u in pa_idx[j] if (j, u) in D and H[s][u] is not None]
                if pairs:
                    U, cnt = torch.unique(torch.cat(pairs, dim=0), dim=0, return_counts=True)
                    wf = cnt.to(torch.float64)
                    val_s = sum(float((wf[st:st + 64] @ mu[U[st:st + 64, None, :] + U[None, :, :]].prod(dim=-1) @ wf).item())
                                for st in range(0, U.shape[0], 64))
                    acc += (k2 if s in T_set else float(s2[s].item())) * val_s
            B[j, t_i] = acc / float(s2[j].item())
    return {"A": A, "B": B}


def effect_risk_lower_bound(
    parents: torch.Tensor, sigma: torch.Tensor, tau: float, targets: list[tuple[int, ...]],
    counts: torch.Tensor, source: int, target: int, *, kappa: float = 1.0,
) -> dict[str, float | int]:
    """Deterministic genie lower bound B(n) <= E[Var(theta | D)] for an allocation (§282 (a))."""
    if (counts.ndim != 1 or counts.shape[0] != len(targets) or counts.is_floating_point()
            or counts.dtype == torch.bool or bool((counts < 0).any())):
        raise ValueError("invalid counts")
    m = effect_risk_moments(parents, sigma, tau, targets, source, target, kappa=kappa)
    A, B, active = m["A"], m["B"], m["A"] > 0.0
    if not bool(active.any()):
        return {"bound": 0.0, "node": -1}
    vals = torch.where(active, (A * A) / (A / (float(tau) ** 2) + B @ counts.to(torch.float64)), -1.0)
    idx = int(torch.argmax(vals).item())
    return {"bound": float(vals[idx].item()), "node": idx}


def risk_lower_bound_allocation(
    parents: torch.Tensor, sigma: torch.Tensor, tau: float, targets: list[tuple[int, ...]],
    budget: int, source: int, target: int, *, kappa: float = 1.0, max_iter: int = 2000,
) -> dict[str, torch.Tensor | float | int]:
    """Convex program lower bound B*(N) <= min R(n) via entropic mirror descent (§282 (c))."""
    if budget < 0 or max_iter < 1 or len(targets) < 1:
        raise ValueError("budget must be >= 0, max_iter >= 1, and targets non-empty")
    m = effect_risk_moments(parents, sigma, tau, targets, source, target, kappa=kappa)
    A, B, K, dev = m["A"], m["B"], len(targets), sigma.device
    xi, active = torch.full((K,), 1.0 / K, dtype=torch.float64, device=dev), A > 0.0
    if not bool(active.any()):
        return {"weights": xi, "value": 0.0, "lower": 0.0, "gap": 0.0, "iterations": 0}
    Aa, Ba, inv_tau2, N = A[active], B[active], 1.0 / (float(tau) ** 2), float(budget)
    best_val, best_xi, best_low, iters = float("inf"), xi.clone(), float("-inf"), 0
    for t in range(max_iter):
        iters, denom = t + 1, inv_tau2 * Aa + N * (Ba @ xi)
        vals = (Aa * Aa) / denom
        j = int(torch.argmax(vals).item())
        val = float(vals[j].item())
        if val < best_val:
            best_val, best_xi = val, xi.clone()
        g = -N * (Aa[j] * Aa[j]) * Ba[j] / (denom[j] * denom[j])
        best_low = max(best_low, val + float((g.min() - (xi @ g)).item()))
        g_inf = float(g.abs().max().item())
        if best_val - best_low <= 1e-9 * best_val or g_inf == 0.0:
            break
        xi = xi * torch.exp(-(0.5 / ((t + 1) ** 0.5)) * g / g_inf)
        xi = xi / xi.sum()
    return {"weights": best_xi, "value": best_val, "lower": best_low, "gap": best_val - best_low, "iterations": iters}


def graph_posterior(
    X: torch.Tensor, targets: list[tuple[int, ...]], candidates: torch.Tensor,
    sigma: torch.Tensor, tau: float, *, phi: str = "identity", prior: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Exact node-factorised marginal likelihood and graph posterior with unknown weights (§284 (a))."""
    if X.ndim != 2 or X.dtype != torch.float64:
        raise ValueError("X must be a float64 (n, q) tensor")
    n, q, dev = int(X.shape[0]), int(X.shape[1]), X.device
    if (len(targets) != n or candidates.dtype != torch.bool or candidates.ndim != 3
            or candidates.shape[0] < 1 or candidates.shape[1:] != (q, q)
            or sigma.dtype != torch.float64 or sigma.shape != (q,) or bool((sigma <= 0.0).any())
            or tau <= 0.0 or phi not in ("identity", "tanh")):
        raise ValueError("invalid graph_posterior inputs")
    K = int(candidates.shape[0])
    if prior is not None and (prior.dtype != torch.float64 or prior.shape != (K,)
                              or bool((prior < 0.0).any()) or float(prior.sum().item()) <= 0.0):
        raise ValueError("prior must be a non-negative float64 (K,) tensor with positive sum")
    Z = torch.tanh(X) if phi == "tanh" else X
    targeted = torch.zeros((n, q), dtype=torch.bool, device=dev)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    log_marginal, tau_f, tau2 = torch.zeros(K, dtype=torch.float64, device=dev), float(tau), float(tau) ** 2
    for j in range(q):
        R = torch.nonzero(~targeted[:, j], as_tuple=False).flatten()
        nj = int(R.numel())
        if nj == 0:
            continue
        y, s2, Zr = X[R, j], float(sigma[j].item() ** 2), Z[R]
        log_marginal = log_marginal + (-0.5 * nj * float(torch.log(2.0 * torch.pi * (sigma[j] ** 2)).item()) - float((y @ y).item()) / (2.0 * s2))
        for k in range(K):
            pa = torch.nonzero(candidates[k, j], as_tuple=False).flatten()
            pj = int(pa.numel())
            if pj == 0:
                continue
            F = Zr[:, pa]
            A = torch.eye(pj, dtype=torch.float64, device=dev) + (tau2 / s2) * (F.T @ F)
            L = torch.linalg.cholesky(0.5 * (A + A.T))
            u = torch.linalg.solve_triangular(L, (tau_f / s2) * (F.T @ y).unsqueeze(-1), upper=False).squeeze(-1)
            log_marginal[k] = log_marginal[k] - L.diagonal().log().sum() + 0.5 * (u @ u)
    log_pi = torch.zeros(K, dtype=torch.float64, device=dev) if prior is None else prior.log()
    return {"log_marginal": log_marginal, "posterior": torch.softmax(log_pi + log_marginal, dim=0)}


def _pooled_graph_kl(
    moments: list[list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]]],
    targets: list[tuple[int, ...]], sigma: torch.Tensor, xi: torch.Tensor, *, with_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    K, M, q, dev, s2 = len(moments), len(targets), int(sigma.shape[0]), sigma.device, sigma.square()
    rates = torch.zeros(K, dtype=torch.float64, device=dev)
    all_betas: list[list[torch.Tensor | None]] = [[None] * q for _ in range(K)]
    for k in range(K):
        total = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for j in range(q):
            act = [(t_i, moments[k][t_i][j]) for t_i in range(M) if moments[k][t_i][j] is not None]
            if not act:
                continue
            r_j = sum((xi[t_i] for t_i, _ in act), torch.tensor(0.0, dtype=torch.float64, device=dev))
            s_j = sum((xi[t_i] * m[2] for t_i, m in act), torch.tensor(0.0, dtype=torch.float64, device=dev))
            pj = int(act[0][1][1].shape[0])
            if pj == 0:
                total = total + (s_j - r_j * s2[j]) / (2.0 * s2[j])
            else:
                C_j = sum((xi[t_i] * m[0] for t_i, m in act), torch.zeros((pj, pj), dtype=torch.float64, device=dev))
                d_j = sum((xi[t_i] * m[1] for t_i, m in act), torch.zeros((pj,), dtype=torch.float64, device=dev))
                beta = torch.linalg.pinv(C_j) @ d_j
                total = total + (s_j - (d_j @ beta) - r_j * s2[j]) / (2.0 * s2[j])
                all_betas[k][j] = beta
        rates[k] = total
    if not with_grad:
        return rates, None
    km = int(torch.argmin(rates).item())
    sg = torch.zeros(M, dtype=torch.float64, device=dev)
    for t_i in range(M):
        acc = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for j in range(q):
            m = moments[km][t_i][j]
            if m is None:
                continue
            C_jt, d_jt, s_jt = m
            b_j = all_betas[km][j]
            acc = acc + ((s_jt - s2[j]) if b_j is None else (s_jt - 2.0 * (b_j @ d_jt) + (b_j @ (C_jt @ b_j)) - s2[j])) / (2.0 * s2[j])
        sg[t_i] = acc
    return rates, sg


def _pooled_rate_se(
    samples: list[torch.Tensor], alternatives: torch.Tensor, targets: list[tuple[int, ...]],
    sigma: torch.Tensor, xi: torch.Tensor, phi: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual-form pooled rate S and delta-method SE using pinv (§312 (b)–(c))."""
    K, M, q, dev, s2 = int(alternatives.shape[0]), len(targets), int(sigma.shape[0]), sigma.device, sigma.square()
    t_sets = [set(T) for T in targets]
    z_list = [torch.tanh(X) if phi == "tanh" else X for X in samples]
    rates = torch.zeros(K, dtype=torch.float64, device=dev)
    se = torch.zeros(K, dtype=torch.float64, device=dev)
    for k in range(K):
        u_list = [torch.zeros(int(X.shape[0]), dtype=torch.float64, device=dev) for X in samples]
        total = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for j in range(q):
            act = [t_i for t_i in range(M) if j not in t_sets[t_i]]
            if not act:
                continue
            P = torch.nonzero(alternatives[k, j], as_tuple=False).flatten()
            r_j = sum((xi[t_i] for t_i in act), torch.tensor(0.0, dtype=torch.float64, device=dev))
            if P.numel() == 0:
                beta = None
            else:
                pj = int(P.numel())
                C_j = torch.zeros((pj, pj), dtype=torch.float64, device=dev)
                d_j = torch.zeros((pj,), dtype=torch.float64, device=dev)
                for t_i in act:
                    Zt = z_list[t_i][:, P]
                    dt = float(samples[t_i].shape[0])
                    C_j = C_j + xi[t_i] * ((Zt.T @ Zt) / dt)
                    d_j = d_j + xi[t_i] * ((Zt.T @ samples[t_i][:, j]) / dt)
                beta = torch.linalg.pinv(C_j) @ d_j
            acc = torch.tensor(0.0, dtype=torch.float64, device=dev)
            for t_i in act:
                e_tj = samples[t_i][:, j] if beta is None else samples[t_i][:, j] - z_list[t_i][:, P] @ beta
                e2 = e_tj.square()
                acc = acc + xi[t_i] * e2.mean()
                u_list[t_i] = u_list[t_i] + e2 / (2.0 * s2[j])
            total = total + (acc - r_j * s2[j]) / (2.0 * s2[j])
        rates[k] = total
        se2 = sum(
            (xi[t_i].square() * u_list[t_i].var(correction=1) / float(u_list[t_i].shape[0]) for t_i in range(M)),
            torch.tensor(0.0, dtype=torch.float64, device=dev),
        )
        se[k] = se2.clamp_min(0.0).sqrt()
    return rates, se


def graph_kl_rates(
    weights: torch.Tensor, parents: torch.Tensor, alternatives: torch.Tensor,
    sigma: torch.Tensor, targets: list[tuple[int, ...]], *,
    phi: str = "identity", kappa: float = 1.0, draws: int = 0, generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor | list[list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]]]]:
    """Exact (identity) or Monte Carlo (tanh) per-unit KL discrimination rates and moments (§286 (a))."""
    if (weights.ndim != 2 or weights.dtype != torch.float64 or weights.shape[0] != weights.shape[1]
            or parents.dtype != torch.bool or parents.shape != weights.shape
            or alternatives.dtype != torch.bool or alternatives.ndim != 3 or alternatives.shape[0] < 1
            or alternatives.shape[1:] != weights.shape
            or sigma.dtype != torch.float64 or sigma.shape != (weights.shape[0],) or bool((sigma <= 0.0).any())
            or not targets or kappa <= 0.0 or phi not in ("identity", "tanh")):
        raise ValueError("invalid graph_kl_rates inputs")
    if phi == "tanh" and draws <= 0:
        raise ValueError("draws must be positive for phi='tanh'")
    K, q, M, dev = int(alternatives.shape[0]), int(weights.shape[0]), len(targets), weights.device
    W_a = torch.where(parents, weights, torch.zeros_like(weights))
    pa_alt = [[torch.nonzero(alternatives[k, j], as_tuple=False).flatten() for j in range(q)] for k in range(K)]
    t_sets = [set(T) for T in targets]
    if phi == "identity":
        covs = scm_covariances(W_a, targets, sigma, s=kappa)
        zz_list, zx_list, xx_list = covs, covs, [S.diagonal() for S in covs]
    else:
        pa_a, topo = _topo_order(parents)
        zz_list, zx_list, xx_list, samples = [], [], [], []
        for T_set in t_sets:
            zz, zx, xx = torch.zeros((q, q), dtype=torch.float64, device=dev), torch.zeros((q, q), dtype=torch.float64, device=dev), torch.zeros(q, dtype=torch.float64, device=dev)
            chunks = []
            for start in range(0, draws, 100_000):
                B = min(100_000, draws - start)
                X = torch.empty((B, q), dtype=torch.float64, device=dev)
                for j in topo:
                    noise = torch.randn((B,), dtype=torch.float64, device=dev, generator=generator)
                    if j in T_set:
                        X[:, j] = float(kappa) * noise
                    else:
                        X[:, j] = (torch.tanh(X[:, pa_a[j]]) @ W_a[j, pa_a[j]] if pa_a[j] else 0.0) + sigma[j] * noise
                Z = torch.tanh(X)
                zz, zx, xx = zz + Z.T @ Z, zx + Z.T @ X, xx + (X * X).sum(dim=0)
                chunks.append(X)
            samples.append(torch.cat(chunks, dim=0))
            zz_list.append(zz / draws); zx_list.append(zx / draws); xx_list.append(xx / draws)
    s2, rates = sigma.square(), torch.zeros((K, M), dtype=torch.float64, device=dev)
    moments = [[[None for _ in range(q)] for _ in range(M)] for _ in range(K)]
    for k in range(K):
        for t_i, T_set in enumerate(t_sets):
            ZZ, ZX, XX, acc = zz_list[t_i], zx_list[t_i], xx_list[t_i], torch.tensor(0.0, dtype=torch.float64, device=dev)
            for j in range(q):
                if j in T_set:
                    continue
                P = pa_alt[k][j]
                C_jt, d_jt, s_jt = ZZ[P][:, P], ZX[P, j], XX[j]
                moments[k][t_i][j] = (C_jt, d_jt, s_jt)
                acc = acc + ((s_jt - s2[j]) if P.numel() == 0 else (s_jt - (d_jt @ (torch.linalg.pinv(C_jt) @ d_jt)) - s2[j])) / (2.0 * s2[j])
            rates[k, t_i] = acc
    out_dict: dict[str, torch.Tensor | list[torch.Tensor] | list[list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]]]] = {
        "rates": rates, "moments": moments,
    }
    if phi == "tanh":
        out_dict["samples"] = samples
    return out_dict


def graph_rate_allocation(
    weights: torch.Tensor, parents: torch.Tensor, alternatives: torch.Tensor,
    sigma: torch.Tensor, targets: list[tuple[int, ...]], *,
    phi: str = "identity", kappa: float = 1.0, draws: int = 0,
    generator: torch.Generator | None = None, max_iter: int = 2000, z: float = 1.645,
) -> dict[str, torch.Tensor | float | int]:
    """Maximise min_k K_xi(a, b_k) over the intervention simplex by entropic mirror ascent (§286 (b)).

    For ``phi='tanh'``, alternatives with ``S - z * se <= 0`` at uniform weights are flagged
    ``unresolved``, excluded from the max-min, and are not shown indistinguishable (§312 (d)).
    No optimality certificate is claimed.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    out = graph_kl_rates(weights, parents, alternatives, sigma, targets,
                         phi=phi, kappa=kappa, draws=draws, generator=generator)
    moments, M, K, dev = out["moments"], len(targets), int(alternatives.shape[0]), weights.device
    xi = torch.full((M,), 1.0 / M, dtype=torch.float64, device=dev)
    if phi == "tanh":
        samples = out["samples"]
        s_u, se_u = _pooled_rate_se(samples, alternatives, targets, sigma, xi, phi)
        unresolved = (s_u - float(z) * se_u) <= 0.0
        if bool(unresolved.all()):
            raise ValueError("no alternative resolved at this draw count; increase draws")
        res_idx = torch.nonzero(~unresolved, as_tuple=False).flatten().tolist()
        sub_moments = [moments[i] for i in res_idx]
        cur_rates, sg = _pooled_graph_kl(sub_moments, targets, sigma, xi, with_grad=True)
    else:
        unresolved = torch.zeros(K, dtype=torch.bool, device=dev)
        sub_moments = moments
        cur_rates, sg = _pooled_graph_kl(moments, targets, sigma, xi, with_grad=True)
        if bool((alternatives == parents.unsqueeze(0)).all(dim=(-2, -1)).any()) or bool((cur_rates <= 1e-14).any()):
            raise ValueError("indistinguishable alternative (K_xi == 0 for all xi)")
    best_xi, best_rates, best_val = xi.clone(), cur_rates.clone(), float(cur_rates.min().item())
    for t in range(max_iter):
        eta = 0.5 / ((t + 1) ** 0.5)
        xi = xi * torch.exp(eta * (sg - sg.max()))
        xi = xi / xi.sum()
        cur_rates, sg = _pooled_graph_kl(sub_moments, targets, sigma, xi, with_grad=(t + 1 < max_iter))
        val = float(cur_rates.min().item())
        if val > best_val:
            best_val, best_xi, best_rates = val, xi.clone(), cur_rates.clone()
    if phi == "tanh":
        s_all, se_all = _pooled_rate_se(samples, alternatives, targets, sigma, best_xi, phi)
        se_out = torch.where(unresolved, torch.full_like(se_all, float("nan")), se_all)
        rates_out = s_all.clamp_min(0.0)
    else:
        se_out = torch.zeros(K, dtype=torch.float64, device=dev)
        rates_out = best_rates
    return {
        "weights": best_xi, "value": best_val, "rates": rates_out,
        "iterations": max_iter, "unresolved": unresolved, "se": se_out,
    }


def graph_posterior_rate_allocation(
    graphs: torch.Tensor, prior: torch.Tensor, weight_means: torch.Tensor,
    weight_covs: list[torch.Tensor], sigma: torch.Tensor, targets: list[tuple[int, ...]], *,
    phi: str = "identity", kappa: float = 1.0, weight_draws: int = 64, draws: int = 0,
    generator: torch.Generator | None = None, max_iter: int = 2000,
) -> dict[str, torch.Tensor | float | int]:
    """Maximise the §300 posterior-robust stage-2 rate F(ξ) by entropic mirror ascent (Monte Carlo over weights, §300 (d)).

    No optimality certificate is claimed; `se` is the §300 (d) standard error of `value`.
    """
    if weight_draws < 2 or max_iter < 1:
        raise ValueError("weight_draws must be >= 2 and max_iter >= 1")
    if graphs.ndim != 3 or graphs.shape[1] != graphs.shape[2] or graphs.dtype != torch.bool:
        raise ValueError("graphs must be a (K, q, q) bool tensor")
    K, q, _ = graphs.shape
    if (
        prior.ndim != 1 or prior.shape[0] != K
        or bool((prior < 0).any()) or abs(float(prior.sum().item()) - 1.0) > 1e-12
    ):
        raise ValueError("prior must be a (K,) nonnegative tensor summing to 1")
    if weight_means.shape != (K, q, q) or len(weight_covs) != K:
        raise ValueError("weight_means must have shape (K, q, q) and len(weight_covs) == K")

    dev = weight_means.device
    active: list[tuple[float, list]] = []
    for a in range(K):
        pi_a = float(prior[a].item())
        if pi_a <= 0.0:
            continue
        edges = torch.nonzero(graphs[a], as_tuple=False)
        e_a = edges.shape[0]
        cov = weight_covs[a].to(dtype=torch.float64, device=dev)
        if cov.shape != (e_a, e_a):
            raise ValueError(f"weight_covs[{a}] must have shape ({e_a}, {e_a})")
        B_a = [
            b for b in range(K)
            if b != a and float(prior[b].item()) > 0.0 and bool((graphs[a] & ~graphs[b]).any())
        ]
        if not B_a:
            continue
        if e_a > 0:
            m_a = weight_means[a, edges[:, 0], edges[:, 1]].to(dtype=torch.float64, device=dev)
            evals, evecs = torch.linalg.eigh(cov)
            sqrt_cov = (evecs * torch.sqrt(evals.clamp(min=0.0)).unsqueeze(0)) @ evecs.T
            z = torch.randn((weight_draws, e_a), dtype=torch.float64, device=dev, generator=generator)
            w_samples = m_a.unsqueeze(0) + z @ sqrt_cov.T
        moms_a = []
        alts = graphs[B_a]
        for r in range(weight_draws):
            W = torch.zeros((q, q), dtype=torch.float64, device=dev)
            if e_a > 0:
                W[edges[:, 0], edges[:, 1]] = w_samples[r]
            moms_a.append(
                graph_kl_rates(
                    W, graphs[a], alts, sigma, targets,
                    phi=phi, kappa=kappa, draws=draws, generator=generator,
                )["moments"]
            )
        active.append((pi_a, moms_a))
    if not active:
        raise ValueError("no distinguishable competitor")

    M, s2 = len(targets), sigma.to(dtype=torch.float64, device=dev).square()
    # Pre-stack moments across R replicates for each (a, k, j) to keep mirror ascent fast.
    stacked: list[tuple[float, list[list[tuple[list[int], torch.Tensor, torch.Tensor | None, torch.Tensor | None]]]]] = []
    for pi_a, moms_a in active:
        Ka = len(moms_a[0])
        per_k = []
        for k in range(Ka):
            per_j = []
            for j in range(q):
                act = [t_i for t_i in range(M) if moms_a[0][k][t_i][j] is not None]
                if not act:
                    per_j.append(([], torch.empty(0, dtype=torch.float64, device=dev), None, None))
                    continue
                s_stack = torch.stack([torch.stack([moms_a[r][k][t_i][j][2] for t_i in act]) for r in range(weight_draws)])
                pj = int(moms_a[0][k][act[0]][j][1].shape[0])
                if pj == 0:
                    per_j.append((act, s_stack, None, None))
                else:
                    C_stack = torch.stack([torch.stack([moms_a[r][k][t_i][j][0] for t_i in act]) for r in range(weight_draws)])
                    d_stack = torch.stack([torch.stack([moms_a[r][k][t_i][j][1] for t_i in act]) for r in range(weight_draws)])
                    per_j.append((act, s_stack, C_stack, d_stack))
            per_k.append(per_j)
        stacked.append((pi_a, per_k))

    def _eval(xi_cur: torch.Tensor, with_grad: bool) -> tuple[float, float, torch.Tensor | None]:
        val, var_sum = 0.0, 0.0
        sg_sum = torch.zeros_like(xi_cur) if with_grad else None
        for pi_a, per_k in stacked:
            Ka = len(per_k)
            rates = torch.zeros((Ka, weight_draws), dtype=torch.float64, device=dev)
            betas: list[list[torch.Tensor | None]] = [[None] * q for _ in range(Ka)]
            for k, per_j in enumerate(per_k):
                tot = torch.zeros(weight_draws, dtype=torch.float64, device=dev)
                for j, (act, s_st, C_st, d_st) in enumerate(per_j):
                    if not act:
                        continue
                    w_a = xi_cur[act]
                    r_j = w_a.sum()
                    s_j = (s_st * w_a).sum(dim=1)
                    if C_st is None:
                        tot = tot + (s_j - r_j * s2[j]) / (2.0 * s2[j])
                    else:
                        C_j = (C_st * w_a[None, :, None, None]).sum(dim=1)
                        d_j = (d_st * w_a[None, :, None]).sum(dim=1)
                        beta = (torch.linalg.pinv(C_j) @ d_j.unsqueeze(-1)).squeeze(-1)
                        tot = tot + (s_j - (d_j * beta).sum(dim=1) - r_j * s2[j]) / (2.0 * s2[j])
                        betas[k][j] = beta
                rates[k] = tot
            zt, km = rates.min(dim=0)
            val += pi_a * float(zt.mean().item())
            s2_z = 0.0 if bool((zt == zt[0]).all()) else float(zt.var(unbiased=True).item())
            var_sum += (pi_a * pi_a) * s2_z / weight_draws
            if with_grad:
                sg_a = torch.zeros_like(xi_cur)
                for k, per_j in enumerate(per_k):
                    mask = km == k
                    if not bool(mask.any()):
                        continue
                    for j, (act, s_st, C_st, d_st) in enumerate(per_j):
                        if not act:
                            continue
                        b_j = betas[k][j]
                        if b_j is None:
                            contrib = (s_st[mask] - s2[j]).sum(dim=0) / (2.0 * s2[j])
                        else:
                            bm = b_j[mask]
                            c_quad = torch.einsum("ri,rtij,rj->rt", bm, C_st[mask], bm)
                            d_lin = torch.einsum("ri,rti->rt", bm, d_st[mask])
                            contrib = (s_st[mask] - 2.0 * d_lin + c_quad - s2[j]).sum(dim=0) / (2.0 * s2[j])
                        sg_a[act] = sg_a[act] + contrib
                sg_sum = sg_sum + (pi_a / weight_draws) * sg_a
        return val, var_sum ** 0.5, sg_sum

    xi = torch.full((M,), 1.0 / M, dtype=torch.float64, device=dev)
    best_val, best_se, sg = _eval(xi, with_grad=True)
    best_xi = xi.clone()
    for t in range(max_iter):
        eta = 0.5 / ((t + 1) ** 0.5)
        xi = xi * torch.exp(eta * (sg - sg.max()))
        xi = xi / xi.sum()
        val, se, sg = _eval(xi, with_grad=(t + 1 < max_iter))
        if val > best_val:
            best_val, best_se, best_xi = val, se, xi.clone()
    return {"weights": best_xi, "value": best_val, "se": best_se, "iterations": max_iter}


_GL512_CACHE: tuple[torch.Tensor, torch.Tensor] | None = None


def _gl_nodes_512() -> tuple[torch.Tensor, torch.Tensor]:
    global _GL512_CACHE
    if _GL512_CACHE is None:
        k = torch.arange(1, 512, dtype=torch.float64)
        beta = k / torch.sqrt(4.0 * k * k - 1.0)
        J = torch.diag(beta, 1) + torch.diag(beta, -1)
        x, V = torch.linalg.eigh(J)
        _GL512_CACHE = (6.0 * (x + 1.0), 12.0 * (V[0] ** 2))
    return _GL512_CACHE


def _pair_eigvals(covs: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    lams = []
    for idx in range(len(covs[0])):
        L = torch.linalg.cholesky(covs[0][idx])
        M = torch.linalg.solve_triangular(L, covs[1][idx], upper=False)
        M = torch.linalg.solve_triangular(L, M.T, upper=False).T
        lams.append(torch.linalg.eigvalsh(0.5 * (M + M.T)).to(dtype=torch.float64))
    return lams


def _pair_g_terms(covs: list[list[torch.Tensor]], lams: list[torch.Tensor] | None = None) -> torch.Tensor:
    t, _ = _gl_nodes_512()
    z = torch.complex(torch.full_like(t, 0.5), t)
    one_minus_z = 1.0 - z
    rows = []
    for lam_i in (_pair_eigvals(covs) if lams is None else lams):
        lam = lam_i.to(device=t.device, dtype=torch.float64)
        log_lam = torch.log(lam)[:, None]
        term = 0.5 * (one_minus_z[None, :] * log_lam - torch.log(one_minus_z[None, :] * lam[:, None] + z[None, :]))
        rows.append(term.sum(dim=0))
    return torch.stack(rows, dim=0)


def _pair_global_upper(lams: list[torch.Tensor], prior: torch.Tensor, n: int) -> float:
    p = float(prior[1].item())
    if p <= 0.0 or p >= 1.0:
        return 0.0
    a_max = max(float((0.5 * (1.0 / lam - 1.0 + torch.log(lam)).sum()).item()) for lam in lams)
    b_max = max(float((0.5 * (lam - 1.0 - torch.log(lam)).sum()).item()) for lam in lams)
    p_t = torch.tensor(p, dtype=torch.float64)
    q_t = 1.0 - p_t
    lp, lq = torch.log(p_t), torch.log(q_t)
    u_n = -q_t * torch.logaddexp(lq, lp - n * a_max) - p_t * torch.logaddexp(lp, lq - n * b_max)
    return float(u_n.item())


def _sample_batch(
    W_batch: torch.Tensor, sigma: torch.Tensor, order: list[int],
    targets: list[tuple[int, ...]], Z: torch.Tensor, phi: str,
) -> torch.Tensor:
    D, n, q = Z.shape
    X = torch.zeros((D, n, q), dtype=torch.float64, device=Z.device)
    is_tanh = phi == "tanh"
    targeted = torch.zeros((n, q), dtype=torch.bool, device=Z.device)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    for j in order:
        t_j = targeted[:, j]
        if bool(t_j.any()):
            X[:, t_j, j] = Z[:, t_j, j]
        if bool((~t_j).any()):
            obs = ~t_j
            z_prev = torch.tanh(X[:, obs, :]) if is_tanh else X[:, obs, :]
            X[:, obs, j] = torch.einsum("dmq,dq->dm", z_prev, W_batch[:, j, :]) + sigma[j] * Z[:, obs, j]
    return X


def _sample_weights_batch(
    nodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    q: int, z_w: torch.Tensor,
) -> torch.Tensor:
    D = int(z_w.shape[0])
    W = torch.zeros((D, q, q), dtype=torch.float64, device=z_w.device)
    off = 0
    for j, (pa, mu, _, sqrt_cov) in enumerate(nodes):
        k = int(pa.numel())
        if k > 0:
            W[:, j, pa] = mu.unsqueeze(0) + z_w[:, off:off + k] @ sqrt_cov.T
            off += k
    return W


def _log_pred(
    nodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    X: torch.Tensor, targets: list[tuple[int, ...]], sigma: torch.Tensor, phi: str,
) -> torch.Tensor:
    """Exact integrated stage-2 log predictive density (§309 (b), omitting intervention terms)."""
    D, n, q = X.shape
    Z = torch.tanh(X) if phi == "tanh" else X
    targeted = torch.zeros((n, q), dtype=torch.bool, device=X.device)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    log2pi = torch.log(torch.tensor(2.0 * torch.pi, dtype=torch.float64, device=X.device))
    total = torch.zeros(D, dtype=torch.float64, device=X.device)
    for j, (pa, mu, S, _) in enumerate(nodes):
        R = torch.nonzero(~targeted[:, j], as_tuple=False).flatten()
        m = int(R.numel())
        if m == 0:
            continue
        s2 = sigma[j].square()
        y = X[:, R, j]
        if int(pa.numel()) == 0:
            total = total - 0.5 * (m * (log2pi + torch.log(s2)) + (y * y).sum(dim=1) / s2)
        else:
            H = Z[:, R, :][:, :, pa]
            resid = y - torch.einsum("dmk,k->dm", H, mu)
            HS = torch.einsum("dmk,kl->dml", H, S)
            V = torch.einsum("dmk,dnk->dmn", HS, H)
            V.diagonal(dim1=-2, dim2=-1).add_(s2)
            L = torch.linalg.cholesky(V)
            sol = torch.linalg.solve_triangular(L, resid.unsqueeze(-1), upper=False).squeeze(-1)
            logdet = 2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(dim=1)
            total = total - 0.5 * (m * log2pi + logdet + (sol * sol).sum(dim=1))
    return total


def _prepare_crn(
    pi: torch.Tensor, nodes_list: list, n: int, q: int, draws: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor, torch.Tensor]], torch.Tensor]:
    a_d = torch.multinomial(pi, draws, replacement=True, generator=generator)
    graph_weights = []
    for a in range(int(pi.shape[0])):
        mask = a_d == a
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        e_a = sum(int(pa.numel()) for pa, _, _, _ in nodes_list[a])
        z_w = torch.randn((cnt, e_a), generator=generator, dtype=torch.float64, device=pi.device)
        graph_weights.append((a, mask, _sample_weights_batch(nodes_list[a], q, z_w)))
    Z = torch.randn((draws, n, q), generator=generator, dtype=torch.float64, device=pi.device)
    return a_d, graph_weights, Z


def _eval_u_hat(
    alloc: tuple[int, ...],
    crn: tuple[torch.Tensor, list[tuple[int, torch.Tensor, torch.Tensor]], torch.Tensor],
    pi: torch.Tensor, nodes_list: list, orders: list[list[int]],
    sigma: torch.Tensor, menu: list[tuple[int, ...]], phi: str,
) -> tuple[float, float, torch.Tensor]:
    a_d, graph_weights, Z = crn
    D, K = int(Z.shape[0]), int(pi.shape[0])
    targets = [t for t, c in zip(menu, alloc) for _ in range(c)]
    X = torch.empty_like(Z)
    for a, mask, W_a in graph_weights:
        X[mask] = _sample_batch(W_a, sigma, orders[a], targets, Z[mask], phi)
    log_pi = torch.log(pi.clamp_min(1e-300))
    logits = torch.full((D, K), -float("inf"), dtype=torch.float64, device=pi.device)
    for b in range(K):
        if float(pi[b].item()) > 0.0:
            logits[:, b] = log_pi[b] + _log_pred(nodes_list[b], X, targets, sigma, phi)
    mass = torch.softmax(logits, dim=1)[torch.arange(D, device=pi.device), a_d]
    return float(mass.mean().item()), float(mass.std(unbiased=True).item()) / (D ** 0.5), mass


def _eb_regret_bound(
    h: tuple[int, ...], masses: dict[tuple[int, ...], torch.Tensor],
    draws: int, P: int, alpha_eff: float,
) -> float:
    if len(masses) <= 1:
        return 0.0
    L = float(torch.log(torch.tensor(2.0 * P / alpha_eff, dtype=torch.float64)).item())
    m_h = masses[h]
    g = 0.0
    for a, m_a in masses.items():
        if a == h:
            continue
        diff = m_a - m_h
        x_ah = float(diff.mean().item())
        v_ah = float(diff.var(unbiased=True).item())
        b_ah = (2.0 * v_ah * L / draws) ** 0.5 + 14.0 * L / (3.0 * (draws - 1))
        g = max(g, x_ah + b_ah)
    return g


_BETTING_GRID = (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9)


def _betting_regret_bound(
    h: tuple[int, ...], masses: dict[tuple[int, ...], torch.Tensor],
    P: int, alpha: float,
) -> float:
    """Variance-adaptive anytime-valid paired regret bound (§320 (a)/(c))."""
    if len(masses) <= 1:
        return 0.0
    m_h = masses[h]
    dev = m_h.device
    D = int(m_h.numel())
    L = torch.log(torch.tensor(8.0 * P / alpha, dtype=torch.float64, device=dev))
    lam = torch.tensor(_BETTING_GRID, dtype=torch.float64, device=dev)
    psi = -torch.log1p(-lam) - lam
    denom = torch.arange(1, D + 1, dtype=torch.float64, device=dev)
    g = 0.0
    for a, m_a in masses.items():
        if a == h:
            continue
        x = (m_a - m_h).to(dtype=torch.float64)
        S = torch.cumsum(x, dim=0)
        h_t = (S - x) / denom
        Q_D = (x - h_t).square().sum()
        x_bar = S[-1] / D
        r_D = ((2.0 * L + psi * (0.5 * Q_D)) / (D * lam)).min()
        g = max(g, float((x_bar + r_D).item()))
    return g


def graph_mass_allocation(
    graphs: torch.Tensor, prior: torch.Tensor, weight_means: torch.Tensor,
    weight_covs: list[torch.Tensor], sigma: torch.Tensor, targets: list[tuple[int, ...]],
    n: int, *, phi: str = "identity",
    starts: list[torch.Tensor | list[int] | tuple[int, ...]] | None = None,
    draws: int = 400, step: int = 5, generator: torch.Generator | None = None,
    alpha: float | None = None, epsilon: float | None = None,
    cs: str = "bernstein",
) -> dict[str, torch.Tensor | float | int | bool]:
    """Choose stage-2 counts by MC expected true-graph posterior mass (U_hat, §309 (b))."""
    if graphs.ndim != 3 or graphs.shape[1] != graphs.shape[2] or graphs.dtype != torch.bool:
        raise ValueError("graphs must be a (K, q, q) bool tensor")
    K, q, _ = graphs.shape
    if (
        prior.ndim != 1 or prior.shape[0] != K
        or bool((prior < 0).any()) or abs(float(prior.sum().item()) - 1.0) > 1e-12
    ):
        raise ValueError("prior must be a (K,) nonnegative tensor summing to 1")
    if weight_means.shape != (K, q, q) or len(weight_covs) != K:
        raise ValueError("weight_means must have shape (K, q, q) and len(weight_covs) == K")
    if sigma.dtype != torch.float64 or sigma.shape != (q,) or bool((sigma <= 0.0).any()):
        raise ValueError("sigma must be a positive float64 tensor of shape (q,)")
    if not targets or phi not in ("identity", "tanh") or n < 1 or draws < 2 or step < 1:
        raise ValueError("invalid graph_mass_allocation arguments")
    if epsilon is not None and alpha is None:
        raise ValueError("epsilon requires alpha")
    if alpha is not None and not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if epsilon is not None and not (epsilon > 0.0):
        raise ValueError("epsilon must be positive")
    if cs not in ("bernstein", "betting"):
        raise ValueError("cs must be 'bernstein' or 'betting'")
    dev, M = weight_means.device, len(targets)
    pi = prior.to(dtype=torch.float64, device=dev)
    sig = sigma.to(dtype=torch.float64, device=dev)
    empty_pa = torch.empty(0, dtype=torch.long, device=dev)
    empty_v = torch.empty(0, dtype=torch.float64, device=dev)
    empty_m = torch.empty((0, 0), dtype=torch.float64, device=dev)
    orders, nodes_list = [], []
    for a in range(K):
        _, topo = _topo_order(graphs[a])
        orders.append(topo)
        edges = torch.nonzero(graphs[a], as_tuple=False)
        e_a = int(edges.shape[0])
        cov = weight_covs[a].to(dtype=torch.float64, device=dev)
        if cov.shape != (e_a, e_a):
            raise ValueError(f"weight_covs[{a}] must have shape ({e_a}, {e_a})")
        nodes, off = [], 0
        for j in range(q):
            pa = torch.nonzero(graphs[a, j], as_tuple=False).flatten()
            k = int(pa.numel())
            if k == 0:
                nodes.append((empty_pa, empty_v, empty_m, empty_m))
            else:
                mu = weight_means[a, j, pa].to(dtype=torch.float64, device=dev)
                S = cov[off:off + k, off:off + k]
                evals, evecs = torch.linalg.eigh(0.5 * (S + S.T))
                sqrt_cov = (evecs * torch.sqrt(evals.clamp(min=0.0)).unsqueeze(0)) @ evecs.T
                nodes.append((pa, mu, S, sqrt_cov))
                off += k
        nodes_list.append(nodes)
    if starts is None:
        quot, rem = divmod(n, M)
        start_list = [tuple(quot + (1 if i < rem else 0) for i in range(M))]
    else:
        if not starts:
            raise ValueError("starts must be non-empty")
        start_list = []
        for s in starts:
            ct = tuple(int(v) for v in (s.tolist() if isinstance(s, torch.Tensor) else s))
            if len(ct) != M or any(v < 0 for v in ct) or sum(ct) != n:
                raise ValueError("each start must be nonnegative integers summing to n")
            start_list.append(ct)
    def _run_look(
        crn_look: tuple[torch.Tensor, list[tuple[int, torch.Tensor, torch.Tensor]], torch.Tensor],
        visited: set[tuple[int, ...]],
    ) -> tuple[tuple[int, ...], float, float, dict[tuple[int, ...], tuple[float, float, torch.Tensor]]]:
        cache: dict[tuple[int, ...], tuple[float, float, torch.Tensor]] = {}

        def get_u(cnts: tuple[int, ...]) -> tuple[float, float, torch.Tensor]:
            if cnts not in cache:
                cache[cnts] = _eval_u_hat(cnts, crn_look, pi, nodes_list, orders, sig, targets, phi)
                visited.add(cnts)
            return cache[cnts]

        best_s, (best_su, best_sse, _) = start_list[0], get_u(start_list[0])
        for c in start_list[1:]:
            uc, sec, _ = get_u(c)
            if uc > best_su:
                best_s, best_su, best_sse = c, uc, sec
        best_c, best_u, best_se = best_s, best_su, best_sse
        for i in range(M):
            if best_s[i] < step:
                continue
            for j in range(M):
                if i == j:
                    continue
                cand = list(best_s)
                cand[i] -= step
                cand[j] += step
                ct = tuple(cand)
                uc, sec, _ = get_u(ct)
                if uc > best_u:
                    best_c, best_u, best_se = ct, uc, sec
        for ct in list(visited):
            if ct not in cache:
                uc, sec, _ = get_u(ct)
                if uc > best_u:
                    best_c, best_u, best_se = ct, uc, sec
        return best_c, best_u, best_se, cache

    if alpha is None:
        crn = _prepare_crn(pi, nodes_list, n, q, draws, generator)
        best_c, best_u, best_se, cache = _run_look(crn, set())
        return {
            "counts": torch.tensor(best_c, dtype=torch.long, device=dev),
            "value": best_u, "se": best_se, "evaluated": len(cache),
        }
    comb = 1
    k_c = min(M - 1, n)
    for i in range(1, k_c + 1):
        comb = comb * (n + M - 1 - k_c + i) // i
    N = min(len(start_list) * (1 + M * (M - 1)), comb)
    P = max(1, N * (N - 1))
    if epsilon is None:
        crn = _prepare_crn(pi, nodes_list, n, q, draws, generator)
        best_c, best_u, best_se, cache = _run_look(crn, set())
        masses_map = {c: v[2] for c, v in cache.items()}
        if cs == "betting":
            g_val = _betting_regret_bound(best_c, masses_map, P, alpha)
        else:
            g_val = _eb_regret_bound(best_c, masses_map, draws, P, alpha)
        return {
            "counts": torch.tensor(best_c, dtype=torch.long, device=dev),
            "value": best_u, "se": best_se, "evaluated": len(cache),
            "regret_bound": g_val, "envelope_size": N,
        }
    full_crn = _prepare_crn(pi, nodes_list, n, q, draws * 64, generator)
    a_full, gw_full, Z_full = full_crn
    visited: set[tuple[int, ...]] = set()
    best_c, best_u, best_se, cache, g_val, d_used = start_list[0], 0.0, 0.0, {}, float("inf"), draws
    for r in range(7):
        d_used = draws * (1 << r)
        alpha_r = alpha / ((r + 1) * (r + 2))
        gw_r = []
        for a, mask, W_a in gw_full:
            m_r = mask[:d_used]
            cnt_r = int(m_r.sum().item())
            if cnt_r > 0:
                gw_r.append((a, m_r, W_a[:cnt_r]))
        best_c, best_u, best_se, cache = _run_look((a_full[:d_used], gw_r, Z_full[:d_used]), visited)
        masses_map = {c: v[2] for c, v in cache.items()}
        if cs == "betting":
            g_val = _betting_regret_bound(best_c, masses_map, P, alpha)
        else:
            g_val = _eb_regret_bound(best_c, masses_map, d_used, P, alpha_r)
        if g_val <= epsilon:
            break
    return {
        "counts": torch.tensor(best_c, dtype=torch.long, device=dev),
        "value": best_u, "se": best_se, "evaluated": len(cache),
        "regret_bound": g_val, "envelope_size": N,
        "draws_used": d_used, "certified": bool(g_val <= epsilon),
    }


def _pair_psi_and_grad(
    g_mat: torch.Tensor, prior: torch.Tensor, counts: torch.Tensor, *, need_grad: bool = False,
) -> tuple[float, torch.Tensor | None]:
    p = float(prior[1].item())
    T = int(g_mat.shape[0])
    if p <= 0.0 or p >= 1.0:
        return 0.0, (torch.zeros(T, dtype=torch.float64) if need_grad else None)
    t, w = _gl_nodes_512()
    c_vec = counts.to(device=t.device, dtype=torch.float64)
    log_c = (c_vec.to(torch.complex128)[:, None] * g_mat).sum(dim=0)
    p_t = torch.tensor(p, dtype=torch.float64)
    a = torch.log(p_t / (1.0 - p_t))
    h_p = -p_t * torch.log(p_t) - (1.0 - p_t) * torch.log1p(-p_t)
    scale = torch.sqrt(p_t * (1.0 - p_t))
    w_denom = w / ((0.25 + t * t) * torch.cosh(torch.pi * t))
    c_rot = torch.exp(torch.complex(torch.zeros_like(t), t * a) + log_c)
    psi = float((h_p - scale * (w_denom * c_rot.real).sum()).item())
    if not need_grad:
        return psi, None
    grad = -scale * (w_denom[None, :] * (c_rot[None, :] * g_mat).real).sum(dim=1)
    return psi, grad


def graph_pair_information(covs: list[list[torch.Tensor]], prior: torch.Tensor, counts: torch.Tensor) -> float:
    """Exact mutual information for K = 2 zero-mean Gaussian candidates under any prior (§294 (a)–(c), §295 (a))."""
    if len(covs) != 2:
        raise ValueError("graph_pair_information requires exactly 2 candidates")
    return _pair_psi_and_grad(_pair_g_terms(covs), prior, counts)[0]


def graph_pair_allocation(
    covs: list[list[torch.Tensor]], prior: torch.Tensor, n: int, *, method: str = "enumerate", iters: int = 500,
) -> dict[str, torch.Tensor | float]:
    """K = 2 zero-mean Gaussian allocation by exact enumeration (§294) or real-count mirror ascent (§295).

    U_N − Ψ(y) certifies the global additive suboptimality over all allocations with the same total (§297 (d)).
    """
    if len(covs) != 2:
        raise ValueError("graph_pair_allocation requires exactly 2 candidates")
    if method not in ("enumerate", "mirror"):
        raise ValueError("method must be 'enumerate' or 'mirror'")
    T = len(covs[0])
    lams = _pair_eigvals(covs)
    g_mat = _pair_g_terms(covs, lams)
    u_n = _pair_global_upper(lams, prior, n)
    if method == "enumerate":
        allocs: list[list[int]] = []
        vals: list[float] = []
        for combo in itertools.combinations_with_replacement(range(T), n):
            cnt = [0] * T
            for idx in combo:
                cnt[idx] += 1
            allocs.append(cnt)
            vals.append(_pair_psi_and_grad(g_mat, prior, torch.tensor(cnt, dtype=torch.float64))[0])
        alloc_t = torch.tensor(allocs, dtype=torch.long)
        val_t = torch.tensor(vals, dtype=torch.float64)
        best = int(torch.argmax(val_t).item())
        info = float(val_t[best].item())
        return {
            "counts": alloc_t[best], "information": info, "allocations": alloc_t, "values": val_t,
            "global_upper_bound": u_n, "global_gap": float(u_n - info),
        }
    n_f = float(n)
    starts = [torch.full((T,), 1.0 / T, dtype=torch.float64)] + [torch.eye(T, dtype=torch.float64)[i] for i in range(T)]
    best_val, best_xi = -float("inf"), starts[0].clone()
    for xi0 in starts:
        xi = xi0.clone()
        is_vertex = int((xi > 0.0).sum().item()) == 1
        steps = 0 if is_vertex else iters
        for k in range(steps + 1):
            val, grad_n = _pair_psi_and_grad(g_mat, prior, n_f * xi, need_grad=(k < steps))
            if val > best_val:
                best_val, best_xi = val, xi.clone()
            if k < steps and grad_n is not None:
                grad_xi = n_f * grad_n
                g_max = float(grad_xi.abs().max().item())
                if g_max > 0.0:
                    step = (0.5 / ((k + 1) ** 0.5)) / g_max
                    xi = xi * torch.exp(step * (grad_xi - grad_xi.max()))
                    xi = xi / xi.sum()
    x = n_f * best_xi
    f = torch.floor(x).to(torch.long)
    r = x - f.to(torch.float64)
    y = f.clone()
    rem = int(n - int(f.sum().item()))
    if rem > 0:
        for i in sorted(range(T), key=lambda idx: (-float(r[idx].item()), idx))[:rem]:
            y[i] += 1
    gap_bound = 0.0
    for i in range(T):
        diff = float(x[i].item()) - float(y[i].item())
        if diff > 0.0:
            e = torch.zeros(T, dtype=torch.float64)
            e[i] = diff
            gap_bound += _pair_psi_and_grad(g_mat, prior, e)[0]
    info = _pair_psi_and_grad(g_mat, prior, y.to(torch.float64))[0]
    return {"counts": y, "information": info, "continuous_information": float(best_val),
            "rounding_gap_bound": float(gap_bound), "weights": best_xi,
            "global_upper_bound": u_n, "global_gap": float(u_n - info)}
