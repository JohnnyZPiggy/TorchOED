"""Known-DAG linear-Gaussian SCM covariances and certified intervention allocation (P16 gate §265)."""

import torch


def scm_parent_covariances(B: torch.Tensor, parents: torch.Tensor, targets: list[tuple[int, ...]],
                           sigma: torch.Tensor, s: float = 1.0) -> list[list[torch.Tensor]]:
    """Interventional parent-vector covariances ``C[t][j] = Sigma_T[pa(j), pa(j)]`` (P16 gate §265 (b))."""
    if (not isinstance(B, torch.Tensor) or B.ndim != 2 or B.shape[0] != B.shape[1] or B.shape[0] < 1
            or B.dtype != torch.float64 or not bool(torch.isfinite(B).all())):
        raise ValueError("B must be a finite square float64 tensor")
    q, dev = B.shape[0], B.device
    if not isinstance(parents, torch.Tensor) or parents.shape != (q, q) or parents.dtype != torch.bool or parents.device != dev:
        raise ValueError("parents must be a bool tensor matching B's shape and device")
    if float(torch.linalg.matrix_power(parents.to(torch.float64), q).abs().max().item()) != 0.0:
        raise ValueError("parents adjacency must be acyclic")
    if bool((B[~parents] != 0.0).any()):
        raise ValueError("B must be zero where parents is False")
    if (not isinstance(sigma, torch.Tensor) or sigma.shape != (q,) or sigma.dtype != torch.float64
            or sigma.device != dev or not bool(torch.isfinite(sigma).all()) or bool((sigma <= 0.0).any())):
        raise ValueError("sigma must be a finite positive float64 tensor of shape (q,)")
    if isinstance(s, bool) or not isinstance(s, (int, float)) or s != s or s == float("inf") or s <= 0.0:
        raise ValueError("s must be a finite positive float")
    if not isinstance(targets, list) or len(targets) < 1:
        raise ValueError("targets must be a non-empty list of tuples of node indices")

    eye = torch.eye(q, dtype=torch.float64, device=dev)
    pa_idx = [torch.nonzero(parents[j], as_tuple=False).flatten() for j in range(q)]
    s2, out = float(s) ** 2, []
    for T in targets:
        if any(isinstance(k, bool) or not isinstance(k, int) or k < 0 or k >= q for k in T):
            raise ValueError(f"invalid target tuple {T}")
        B_t, var = B.clone(), sigma.square().clone()
        if T:
            idx = list(T)
            B_t[idx], var[idx] = 0.0, s2
        inv = torch.linalg.solve(eye - B_t, eye)
        cov = (inv * var[None, :]) @ inv.T
        cov = 0.5 * (cov + cov.T)
        out.append([cov[pa][:, pa] for pa in pa_idx])
    return out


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
    xi = torch.full((K,), 1.0 / K, dtype=torch.float64, device=dev)
    psi, g, gap = _eval_allocation(xi, blocks, inv_tau2)
    iters = 0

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

        H0 = [inv_tau2 * torch.eye(A_j.shape[-1], dtype=torch.float64, device=dev) + torch.tensordot(xi, A_j, dims=([0], [0])) for A_j in blocks]
        D_mats = [torch.tensordot(d, A_j, dims=([0], [0])) for A_j in blocks]

        def _dpsi(t_val: float) -> float:
            return sum(
                float(torch.cholesky_solve(D_j, torch.linalg.cholesky(0.5 * ((H_j + t_val * D_j) + (H_j + t_val * D_j).T))).diagonal().sum().item())
                for H_j, D_j in zip(H0, D_mats)
            )

        if _dpsi(t_max) >= 0.0:
            step = t_max
        else:
            lo, hi = 0.0, t_max
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _dpsi(mid) > 0.0 else (lo, mid)
            step = 0.5 * (lo + hi)

        xi = (xi + step * d).clamp_min(0.0)
        if is_away and step == t_max:
            xi[a_idx] = 0.0
        xi = xi / xi.sum()
        psi, g, gap = _eval_allocation(xi, blocks, inv_tau2)

    surrogate_eig = 0.5 * psi + 0.5 * total_p * float(sigma.new_tensor(float(tau) ** 2).log().item())
    return {"weights": xi, "value": float(psi), "gap": float(gap), "sensitivities": g,
            "surrogate_eig": float(surrogate_eig), "iterations": iters, "converged": bool(gap <= tol)}
