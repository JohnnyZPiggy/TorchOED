"""D- and V-optimal subset selection on embeddings (P10; §198 (d), §205, §219)."""

import torch


def _select_subset_v(
    Xf: torch.Tensor,
    k: int,
    ridge_f: float,
    max_swaps: int,
    relax_iter: int,
    tol: float,
    B: torch.Tensor,
) -> dict[str, torch.Tensor | float | int | str]:
    m, d = int(Xf.shape[0]), int(Xf.shape[1])
    dev = Xf.device
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    Bs = 0.5 * (B + B.T)

    def _eval_v(idx: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
        Xs = Xf[idx]
        M = ridge_f * eye_d + Xs.T @ Xs
        L = torch.linalg.cholesky(0.5 * (M + M.T))
        H = torch.cholesky_inverse(L)
        HB = H @ Bs
        C = HB @ H
        return float(torch.diagonal(HB).sum().item()), H, 0.5 * (C + C.T)

    # 1. Greedy with O(m d) rank-one updates (§219 (b), (d))
    H = eye_d / ridge_f
    C = Bs / (ridge_f * ridge_f)
    alpha_vec = Xf.pow(2).sum(dim=-1) / ridge_f
    beta_vec = ((Xf @ C) * Xf).sum(dim=-1)
    selected = torch.zeros(m, dtype=torch.bool, device=dev)
    chosen: list[int] = []
    for _ in range(k):
        gains = (beta_vec / (1.0 + alpha_vec)).masked_fill(selected, float("-inf"))
        j = int(gains.argmax().item())
        chosen.append(j)
        selected[j] = True
        xj = Xf[j]
        u, v = H @ xj, C @ xj
        r = 1.0 / (1.0 + float((xj * u).sum().item()))
        bj = float((xj * v).sum().item())
        H = H - r * torch.outer(u, u)
        C = C - r * (torch.outer(u, v) + torch.outer(v, u)) + (r * r * bj) * torch.outer(u, u)
        xu, xv = Xf @ u, Xf @ v
        alpha_vec = alpha_vec - r * xu.pow(2)
        beta_vec = beta_vec - 2.0 * r * xu * xv + (r * r * bj) * xu.pow(2)

    subset = torch.tensor(chosen, dtype=torch.long, device=dev)
    greedy_val, H, C = _eval_v(subset)
    val = greedy_val

    # 2. 1-swap local search with Cholesky refresh (§219 (b), (c))
    swaps = 0
    if k < m and max_swaps > 0:
        for _ in range(max_swaps):
            XH, XC = Xf @ H, Xf @ C
            a_all = (XH * Xf).sum(dim=-1)
            b_all = (XC * Xf).sum(dim=-1)
            a_i, b_i = a_all[subset], b_all[subset]
            q = 1.0 - a_i
            h_mat = XH[subset] @ Xf.T
            c_mat = XC[subset] @ Xf.T
            a_p = a_all[None, :] + h_mat.square() / q[:, None]
            b_p = b_all[None, :] + 2.0 * h_mat * c_mat / q[:, None] + h_mat.square() * (b_i / (q * q))[:, None]
            phi_swap = val + (b_i / q)[:, None] - b_p / (1.0 + a_p)
            phi_swap = torch.where((q[:, None] > 0.0) & torch.isfinite(phi_swap), phi_swap, float("inf"))
            phi_swap[:, subset] = float("inf")
            flat_idx = int(phi_swap.argmin().item())
            i_pos, j_new = divmod(flat_idx, m)
            if float(phi_swap[i_pos, j_new].item()) >= val - 1e-12 * max(1.0, val):
                break
            cand = subset.clone()
            cand[i_pos] = j_new
            new_val, H_new, C_new = _eval_v(cand)
            if val - new_val <= 1e-12 * max(1.0, val):
                break
            subset, val, H, C = cand, new_val, H_new, C_new
            swaps += 1

    # 3. Relaxed Frank-Wolfe lower bound on W_k (§219 (a))
    w = torch.full((m,), float(k) / float(m), dtype=torch.float64, device=dev)
    lower, reason, iters, Xt = 0.0, "max_iter", 0, Xf.T
    for t in range(relax_iter):
        iters = t + 1
        Mw = ridge_f * eye_d + (Xt * w) @ Xf
        Lw = torch.linalg.cholesky(0.5 * (Mw + Mw.T))
        Hw = torch.cholesky_inverse(Lw)
        HB = Hw @ Bs
        phi_w = float(torch.diagonal(HB).sum().item())
        Cw = HB @ Hw
        s = ((Xf @ Cw) * Xf).sum(dim=-1)
        top_vals, top_idx = torch.topk(s, k)
        gap = float(top_vals.sum().item() - (w * s).sum().item())
        lb = max(0.0, phi_w - max(0.0, gap))
        if lb > lower:
            lower = lb
        if val - lower <= tol * max(1.0, abs(val)):
            reason = "converged"
            break
        step = 2.0 / (t + 2.0)
        w.mul_(1.0 - step)
        w[top_idx] += step

    return {
        "subset": subset.sort().values,
        "value": float(val),
        "greedy_value": float(greedy_val),
        "swaps": swaps,
        "lower": float(lower),
        "loss": float(val - lower),
        "iterations": iters,
        "reason": reason,
    }


def select_subset(
    X: torch.Tensor,
    k: int,
    *,
    ridge: float = 1.0,
    max_swaps: int = 200,
    relax_iter: int = 500,
    tol: float = 1e-6,
    criterion: str = "D",
    B: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | float | int | str]:
    """Select a D- or V-optimal size-``k`` subset of rows of ``X`` via greedy + 1-swap + relaxed FW bound.

    For ``criterion="D"`` (§205, §198 (d)), maximizes ``Psi(S) = log det(ridge * I_d + X_S^T X_S) - d log(ridge)``.
    For ``criterion="V"`` (docs/P10_GATE.md §219), minimizes ``Phi_V(S) = tr(B (ridge * I_d + X_S^T X_S)^{-1})``
    for symmetric PSD ``B`` (PSD is the caller's responsibility). Float64 bounds, not interval certificates.
    """
    if (
        not isinstance(X, torch.Tensor)
        or X.ndim != 2
        or X.shape[0] < 1
        or X.shape[1] < 1
        or not X.is_floating_point()
        or not bool(torch.isfinite(X).all())
    ):
        raise ValueError("X must be a finite 2-D floating-point tensor")
    m, d = int(X.shape[0]), int(X.shape[1])
    if type(k) is not int or k < 1 or k > m:
        raise ValueError("k must be an int in [1, m]")
    if isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or ridge <= 0.0 or ridge != ridge or ridge == float("inf"):
        raise ValueError("ridge must be a finite positive float")
    if type(max_swaps) is not int or max_swaps < 0 or type(relax_iter) is not int or relax_iter < 1 or tol < 0.0:
        raise ValueError("invalid solver parameters")
    if criterion not in ("D", "V"):
        raise ValueError("criterion must be 'D' or 'V'")
    if criterion == "D" and B is not None:
        raise ValueError("B must be None when criterion='D'")
    if criterion == "V":
        if (
            not isinstance(B, torch.Tensor)
            or B.shape != (d, d)
            or B.dtype != torch.float64
            or B.device != X.device
            or not bool(torch.isfinite(B).all())
            or not torch.allclose(B, B.T, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError("B must be a finite symmetric float64 (d, d) tensor on X.device when criterion='V'")
        return _select_subset_v(X.to(dtype=torch.float64), k, float(ridge), max_swaps, relax_iter, float(tol), B)

    Xf = X.to(dtype=torch.float64)
    dev = Xf.device
    ridge_f = float(ridge)
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    log_ridge_d = d * torch.tensor(ridge_f, dtype=torch.float64, device=dev).log().item()

    def _eval_subset(idx: torch.Tensor) -> tuple[float, torch.Tensor]:
        Xs = Xf[idx]
        M = ridge_f * eye_d + Xs.T @ Xs
        L = torch.linalg.cholesky(0.5 * (M + M.T))
        return (2.0 * L.diagonal().log().sum().item() - log_ridge_d), L

    # 1. Greedy with Sherman-Morrison O(m d) leverage updates
    M_inv = eye_d / ridge_f
    quad = Xf.pow(2).sum(dim=-1) / ridge_f
    selected = torch.zeros(m, dtype=torch.bool, device=dev)
    chosen: list[int] = []
    for _ in range(k):
        scores = quad.masked_fill(selected, float("-inf"))
        j = int(scores.argmax().item())
        chosen.append(j)
        selected[j] = True
        xj = Xf[j]
        v = M_inv @ xj
        denom = 1.0 + float((xj * v).sum().item())
        M_inv = M_inv - torch.outer(v, v) / denom
        quad = quad - (Xf @ v).pow(2) / denom

    subset = torch.tensor(chosen, dtype=torch.long, device=dev)
    greedy_val, L = _eval_subset(subset)
    val = greedy_val

    # 2. 1-swap local search (rank-2 matrix determinant lemma)
    swaps = 0
    if k < m and max_swaps > 0:
        M_inv = torch.cholesky_inverse(L)
        for _ in range(max_swaps):
            Xs = Xf[subset]
            XM = Xs @ M_inv
            a = (XM * Xs).sum(dim=-1)
            b = ((Xf @ M_inv) * Xf).sum(dim=-1)
            C = XM @ Xf.T
            ratios = (1.0 - a)[:, None] * (1.0 + b)[None, :] + C * C
            ratios[:, subset] = 0.0
            flat_idx = int(ratios.argmax().item())
            i_pos, j_new = divmod(flat_idx, m)
            best_ratio = float(ratios[i_pos, j_new].item())
            if best_ratio <= 1.0 or torch.tensor(best_ratio, dtype=torch.float64).log().item() <= 1e-12:
                break
            cand = subset.clone()
            cand[i_pos] = j_new
            new_val, L_new = _eval_subset(cand)
            if new_val - val <= 1e-12:
                break
            subset, val, L = cand, new_val, L_new
            M_inv = torch.cholesky_inverse(L)
            swaps += 1

    # 3. Relaxed upper bound via Frank-Wolfe on W_k (§198 (d))
    w = torch.full((m,), float(k) / float(m), dtype=torch.float64, device=dev)
    upper = float("inf")
    reason = "max_iter"
    iters = 0
    Xt = Xf.T
    for t in range(relax_iter):
        iters = t + 1
        Mw = ridge_f * eye_d + (Xt * w) @ Xf
        Lw = torch.linalg.cholesky(0.5 * (Mw + Mw.T))
        psi_rel = 2.0 * Lw.diagonal().log().sum().item() - log_ridge_d
        Y = torch.linalg.solve_triangular(Lw, Xt, upper=False)
        g = Y.pow(2).sum(dim=0)
        top_vals, top_idx = torch.topk(g, k)
        gap = float(top_vals.sum().item() - (w * g).sum().item())
        ub = psi_rel + max(0.0, gap)
        if ub < upper:
            upper = ub
        if gap <= tol * max(1.0, abs(psi_rel)):
            reason = "converged"
            break
        alpha = 2.0 / (t + 2.0)
        w.mul_(1.0 - alpha)
        w[top_idx] += alpha

    return {
        "subset": subset.sort().values,
        "value": float(val),
        "greedy_value": float(greedy_val),
        "swaps": swaps,
        "upper": float(upper),
        "loss": float(upper - val),
        "iterations": iters,
        "reason": reason,
    }
