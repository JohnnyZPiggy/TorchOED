"""Linear-Gaussian SCM covariances and certified intervention allocation (P16 gates §265, §267, §268)."""

import torch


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


def graph_information_bounds(covs: list[list[torch.Tensor]], prior: torch.Tensor, counts: torch.Tensor, *,
                             alpha: float = 0.5) -> dict[str, torch.Tensor]:
    """Pairwise-divergence lower (L_alpha) and upper (U) bounds on I(G; D) (P16 gate §267 (a))."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    kl_t, c_t = _pairwise_divergences(covs, alpha)
    kl = torch.einsum("klt,t->kl", kl_t, counts)
    chernoff = torch.einsum("klt,t->kl", c_t, counts)
    log_pi = prior.log()
    lower = -(prior * torch.logsumexp(-chernoff + log_pi[None, :], dim=1)).sum()
    upper = -(prior * torch.logsumexp(-kl + log_pi[None, :], dim=1)).sum()
    return {"lower": lower, "upper": upper, "kl": kl, "chernoff": chernoff}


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
