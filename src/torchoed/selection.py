"""D- and V-optimal subset selection and dual/ridge k-DPP batch selection on embeddings (P10; §198 (d), §205, §219, §222, §230)."""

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


def _dpp_sample(
    Z: torch.Tensor, lam: torch.Tensor, V: torch.Tensor, k: int, generator: torch.Generator | None
) -> tuple[torch.Tensor, float]:
    r, dev, gen_dev = int(lam.numel()), Z.device, (generator.device if generator is not None else Z.device)
    log_lam = torch.log(lam)
    log_E = torch.full((k + 1, r + 1), float("-inf"), dtype=torch.float64, device=dev)
    log_E[0, :] = 0.0
    for j in range(1, r + 1):
        lm = min(j, k)
        log_E[1 : lm + 1, j] = torch.logaddexp(log_E[1 : lm + 1, j - 1], log_lam[j - 1] + log_E[:lm, j - 1])
    us = torch.rand((r + k,), dtype=torch.float64, device=gen_dev, generator=generator)
    log_us, u_items = torch.log(us[:r]).tolist(), us[r:].tolist()
    log_lam_l, log_E_l = log_lam.tolist(), log_E.tolist()
    chosen_j, l_rem = [], k
    for j in range(r, 0, -1):
        if l_rem == 0:
            break
        if l_rem == j or log_us[r - j] < log_lam_l[j - 1] + log_E_l[l_rem - 1][j - 1] - log_E_l[l_rem][j]:
            chosen_j.append(j - 1)
            l_rem -= 1
    Y = Z @ (V[:, chosen_j] * lam[chosen_j].rsqrt())
    Q, rho, chosen, m_eff = torch.eye(k, dtype=torch.float64, device=dev), Y.square().sum(dim=1), [], int(Z.shape[0])
    for step in range(k):
        h = k - step
        if step > 0 and (float(rho.min().item()) < -1e-10 or abs(float(rho.sum().item()) - h) > 1e-6 * h):
            rho = (Y @ Q).square().sum(dim=1)
        cdf = torch.cumsum(rho.clamp_min(0.0), dim=0)
        idx = min(int(torch.searchsorted(cdf, u_items[step] * float(cdf[-1].item())).item()), m_eff - 1)
        chosen.append(idx)
        if step + 1 < k:
            v = Q.T @ Y[idx]
            vh = v / torch.linalg.vector_norm(v)
            rho = rho - (Y @ (Q @ vh)).square()
            w = vh.clone()
            w[0] += 1.0 if float(vh[0].item()) >= 0.0 else -1.0
            w = w / torch.linalg.vector_norm(w)
            Q = (Q - 2.0 * torch.outer(Q @ w, w))[:, 1:]
    return torch.tensor(chosen, dtype=torch.int64, device=dev), log_E_l[k][r]


def _dpp_map(Z: torch.Tensor, lam: torch.Tensor, k: int) -> dict[str, torch.Tensor | float | int]:
    m_eff, d, dev = int(Z.shape[0]), int(Z.shape[1]), Z.device
    rho, U_sel, sel_mask = Z.square().sum(dim=1), torch.empty((d, k), dtype=torch.float64, device=dev), torch.zeros(m_eff, dtype=torch.bool, device=dev)
    chosen, r_vals, rho_vals = [], [], []
    for j in range(k):
        r_vals.append(float(torch.topk(rho.masked_fill(sel_mask, 0.0).clamp_min(0.0), k).values.sum().item()))
        i = int(rho.masked_fill(sel_mask, float("-inf")).argmax().item())
        chosen.append(i)
        sel_mask[i] = True
        rho_vals.append(float(rho[i].item()))
        zi = Z[i]
        for _ in range(2 if j > 0 else 0):
            zi = zi - U_sel[:, :j] @ (U_sel[:, :j].T @ zi)
        u = zi / torch.linalg.vector_norm(zi)
        U_sel[:, j], rho = u, rho - (Z @ u).square()
    log_det = float(torch.tensor(rho_vals, dtype=torch.float64).log().sum().item())
    log_u1 = float(torch.tensor(r_vals, dtype=torch.float64).log().sum().item())
    log_u2 = log_det + k * float(torch.tensor(float(k), dtype=torch.float64).log().item())
    log_upper = min(log_u1, log_u2, float(torch.log(lam[-k:]).sum().item()))
    return {"indices": torch.tensor(chosen, dtype=torch.int64, device=dev), "log_det": log_det, "log_upper": log_upper, "log_gap": log_upper - log_det}


def _dpp_ridge_sample(
    X: torch.Tensor, lam: torch.Tensor, V: torch.Tensor, k: int, ridge: float, generator: torch.Generator | None
) -> tuple[torch.Tensor, float]:
    m, r, dev = int(X.shape[0]), int(lam.numel()), X.device
    gen_dev = generator.device if generator is not None else dev
    j_max = min(k, r)
    log_e = torch.full((j_max + 1,), float("-inf"), dtype=torch.float64, device=dev)
    log_e[0] = 0.0
    for ls in torch.log(lam):
        log_e[1:] = torch.logaddexp(log_e[1:], ls + log_e[:-1])
    js = torch.arange(j_max + 1, dtype=torch.float64, device=dev)
    log_lam = torch.tensor(ridge, dtype=torch.float64, device=dev).log()
    lw = log_e + torch.lgamma(m - js + 1.0) - torch.lgamma(k - js + 1.0) - torch.lgamma(torch.tensor(float(m - k + 1), dtype=torch.float64, device=dev)) + (k - js) * log_lam
    log_z = float(torch.logsumexp(lw, dim=0).item())
    cdf = torch.cumsum(torch.softmax(lw, dim=0), dim=0)
    j_draw = min(int(torch.searchsorted(cdf, float(torch.rand((), dtype=torch.float64, device=gen_dev, generator=generator).item())).item()), j_max)
    t_idx = _dpp_sample(X, lam, V, j_draw, generator)[0] if j_draw > 0 else torch.empty((0,), dtype=torch.int64, device=dev)
    mask = torch.ones(m, dtype=torch.bool, device=dev)
    mask[t_idx] = False
    comp = torch.nonzero(mask, as_tuple=False).squeeze(1)
    return torch.cat((t_idx, comp[torch.randperm(int(comp.numel()), device=gen_dev, generator=generator)[: k - j_draw].to(dev)])), log_z


def _dpp_ridge_map(X: torch.Tensor, k: int, ridge: float) -> dict[str, torch.Tensor | float | int]:
    m, d, dev = int(X.shape[0]), int(X.shape[1]), X.device
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    H, q = eye_d / ridge, X.square().sum(dim=1) / ridge
    sel, chosen, f_cur, u_best = torch.zeros(m, dtype=torch.bool, device=dev), [], 0.0, float("inf")
    for step in range(k):
        deltas = torch.log1p(q.clamp_min(0.0)).masked_fill(sel, float("-inf"))
        u_best = min(u_best, f_cur + float(torch.topk(deltas, min(k, m - step)).values.sum().item()))
        j = int(deltas.argmax().item())
        chosen.append(j)
        sel[j], f_cur = True, f_cur + float(deltas[j].item())
        xj, v = X[j], H @ X[j]
        denom = 1.0 + float((xj * v).sum().item())
        H, q = H - torch.outer(v, v) / denom, q - (X @ v).square() / denom
    if k < m:
        deltas = torch.log1p(q.clamp_min(0.0)).masked_fill(sel, float("-inf"))
        u_best = min(u_best, f_cur + float(torch.topk(deltas, min(k, m - k)).values.sum().item()))
    shift = k * float(torch.tensor(ridge, dtype=torch.float64, device=dev).log().item())
    return {"indices": torch.tensor(chosen, dtype=torch.int64, device=dev), "log_det": shift + f_cur, "log_upper": shift + u_best, "log_gap": u_best - f_cur}


def dpp_batch(
    X: torch.Tensor, k: int, *, mode: str = "sample", given: torch.Tensor | None = None,
    generator: torch.Generator | None = None, rank_tol: float = 1e-10, ridge: float = 0.0,
) -> dict[str, torch.Tensor | float | int]:
    """Exact dual k-DPP sampler, conditioning, and greedy MAP with certificates (§222, §230, docs/P10_GATE.md).

    float64; exact in real arithmetic; the rank tolerance decides the support. Cost O(m d k + d^3).
    """
    if not isinstance(X, torch.Tensor) or X.ndim != 2 or X.dtype != torch.float64 or X.shape[0] < 1 or X.shape[1] < 1 or not bool(torch.isfinite(X).all()):
        raise ValueError("X must be a finite 2-D float64 tensor")
    m, d, dev = int(X.shape[0]), int(X.shape[1]), X.device
    if type(k) is not int or k < 0 or mode not in ("sample", "map") or not (rank_tol > 0.0 and rank_tol != float("inf")):
        raise ValueError("invalid k, mode, or rank_tol")
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    if ridge > 0:
        if given is not None:
            raise ValueError("given is not supported with ridge > 0")
        if k > m:
            raise ValueError(f"k={k} exceeds m={m}")
    avail, Z = None, X
    if given is not None:
        if not isinstance(given, torch.Tensor) or given.ndim != 1 or given.dtype != torch.int64:
            raise ValueError("given must be a 1-D int64 tensor")
        if given.numel() > 0:
            if bool((given < 0).any()) or bool((given >= m).any()) or int(torch.unique(given).numel()) != int(given.numel()) or int(given.numel()) > d:
                raise ValueError("given indices must be distinct, in [0, m), and full row rank")
            Q_A, R_A = torch.linalg.qr(X[given].T, mode="reduced")
            dr = R_A.diagonal().abs()
            if float(dr.max().item()) == 0.0 or float(dr.min().item()) <= rank_tol * float(dr.max().item()):
                raise ValueError("given rows are rank-deficient")
            mask = torch.ones(m, dtype=torch.bool, device=dev)
            mask[given] = False
            avail = torch.nonzero(mask, as_tuple=False).squeeze(1)
            Z = X[avail] - (X[avail] @ Q_A) @ Q_A.T
    evals, evecs = torch.linalg.eigh(0.5 * (Z.T @ Z + (Z.T @ Z).T))
    lam_max = float(evals[-1].item())
    pos = evals > (rank_tol * lam_max) if lam_max > 0.0 else torch.zeros_like(evals, dtype=torch.bool)
    lam, V, r = evals[pos], evecs[:, pos], int(pos.sum().item())
    if ridge == 0 and k > r:
        raise ValueError(f"k={k} exceeds numerical rank r={r}")
    if k == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=dev)
        return {"indices": empty, "rank": r, "log_normalizer": 0.0} if mode == "sample" else {"indices": empty, "rank": r, "log_det": 0.0, "log_upper": 0.0, "log_gap": 0.0}
    if ridge > 0:
        if mode == "sample":
            idx, log_norm = _dpp_ridge_sample(X, lam, V, k, float(ridge), generator)
            return {"indices": idx, "rank": r, "log_normalizer": log_norm}
        res = _dpp_ridge_map(X, k, float(ridge))
        res["rank"] = r
        return res
    if mode == "sample":
        idx, log_norm = _dpp_sample(Z, lam, V, k, generator)
        return {"indices": avail[idx] if avail is not None else idx, "rank": r, "log_normalizer": log_norm}
    res = _dpp_map(Z, lam, k)
    if avail is not None:
        res["indices"] = avail[res["indices"]]  # type: ignore[index]
    res["rank"] = r
    return res

def _cp_prefix(theta: torch.Tensor, size: int) -> torch.Tensor:
    """Log elementary symmetric polynomials for every prefix."""
    count = theta.numel()
    prefix = theta.new_full((size + 1, count + 1), -torch.inf)
    prefix[0] = 0
    for order in range(1, size + 1):
        prefix[order, order:] = torch.logcumsumexp(
            theta[order - 1:] + prefix[order - 1, order - 1:count], dim=0
        )
    return prefix


def _cp_marginals(theta: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = _cp_prefix(theta, size)
    suffix = _cp_prefix(theta.flip((0,)), size).flip((1,))
    excluded = torch.logsumexp(prefix[:size, :-1] + suffix[:size, 1:].flip((0,)), dim=0)
    return (theta + excluded - prefix[size, -1]).exp(), suffix


def _cp_fit(target: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    theta = target.logit()
    theta -= theta.mean()
    for _ in range(1000):
        marginals, suffix = _cp_marginals(theta, size)
        if float((marginals - target).abs().max()) <= 1e-12:
            return theta, suffix
        # Match odds to avoid slow updates for probabilities close to one.
        update = target.logit() - marginals.clamp(1e-300, 1 - torch.finfo(theta.dtype).eps).logit()
        theta += 0.5 * (update - update.mean())
    raise RuntimeError("conditional Poisson fit did not reach the inclusion tolerance")


def _capped_inclusions(mixed: torch.Tensor, n: int) -> torch.Tensor:
    lower, upper = 0.0, 1.0 / float(mixed[mixed > 0].min())
    for _ in range(80):
        midpoint = (lower + upper) / 2
        if float((midpoint * mixed).clamp_max(1).sum()) < n:
            lower = midpoint
        else:
            upper = midpoint
    return ((lower + upper) / 2 * mixed).clamp_max(1)


def evaluation_subset(
    X: torch.Tensor,
    n: int,
    *,
    weights: torch.Tensor | None = None,
    mix: float = 1.0,
    generator: torch.Generator | None = None,
    scale: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Draw a fixed-size evaluation sample and return first and selected pair inclusions.

    With scale, anticipated variance cannot exceed SRS under §239's independent
    residual model with variances proportional to scale squared; realized variance
    can still differ (§238(f)).
    """
    if X.ndim != 2 or X.dtype != torch.float64 or not bool(X.isfinite().all()):
        raise ValueError("X must be a finite 2-D float64 tensor")
    count = X.shape[0]
    if not isinstance(n, int) or not 2 <= n < count or not (0 <= mix <= 1 if scale is not None else 0 < mix <= 1):
        raise ValueError("require 2 <= n < len(X) and a valid mix")
    if scale is not None:
        if (weights is not None or scale.shape != (count,) or scale.dtype != torch.float64
                or not bool(scale.isfinite().all()) or not bool((scale >= 0).all())
                or int((scale > 0).sum()) < n):
            raise ValueError("scale requires no weights and a finite nonnegative float64 vector with at least n positives")
    if weights is not None and (
        weights.shape != (count,) or not bool((weights >= 0).all())
        or abs(float(weights.sum()) - 1.0) > 1e-12
    ):
        raise ValueError("weights must be a nonnegative vector summing to one")
    if (weights is None and scale is None) or mix == 1:
        indices = torch.randperm(count, device=X.device, generator=generator)[:n].sort().values
        inclusion = X.new_full((count,), n / count)
        pair = X.new_full((n, n), n * (n - 1) / (count * (count - 1)))
        pair.diagonal().fill_(n / count)
        return {"indices": indices, "inclusion": inclusion, "pair_inclusion": pair}

    if scale is None:
        mixed = (1 - mix) * weights.to(X) + mix / count
        inclusion = _capped_inclusions(mixed, n)
    else:
        scaled = scale.to(X)
        positive = scaled > 0
        optimal = positive.to(X) if int(positive.sum()) == n else _capped_inclusions(scaled, n)
        inclusion = (1 - mix) * optimal + mix * n / count
        if bool((inclusion <= 0).any()):
            raise ValueError("scale produced a zero inclusion probability; use mix > 0")
    certainty = inclusion == 1
    other = torch.nonzero(~certainty, as_tuple=True)[0]
    size = n - int(certainty.sum())
    if size < 2:
        raise ValueError("conditional Poisson sampling requires at least two non-certainty draws")
    theta, suffix = _cp_fit(inclusion[other], size)
    count_other = theta.numel()
    uniforms = torch.rand(count_other, dtype=X.dtype, device=X.device, generator=generator)
    selected = []
    remaining = size
    for i in range(count_other):
        probability = (theta[i] + suffix[remaining - 1, i + 1] - suffix[remaining, i]).exp()
        if uniforms[i] < probability or count_other - i == remaining:
            selected.append(i)
            remaining -= 1
            if not remaining:
                break
    chosen = other[selected]
    indices = torch.cat((torch.nonzero(certainty, as_tuple=True)[0], chosen)).sort().values
    pair = inclusion[indices, None] * inclusion[indices]
    positions = torch.searchsorted(indices, chosen)
    all_other = torch.arange(count_other, device=X.device)
    for i, selected_i in enumerate(selected[:-1]):
        keep = all_other != selected_i
        conditional, _ = _cp_marginals(theta[keep], size - 1)
        rest = all_other[selected[i + 1:]] - 1
        joint = inclusion[chosen[i]] * conditional[rest]
        pair[positions[i], positions[i + 1:]] = joint
        pair[positions[i + 1:], positions[i]] = joint
    pair.diagonal().copy_(inclusion[indices])
    return {"indices": indices, "inclusion": inclusion, "pair_inclusion": pair}


def evaluation_estimate(
    X: torch.Tensor, scores: torch.Tensor, sample: dict[str, torch.Tensor], coef: torch.Tensor
) -> dict[str, torch.Tensor | float]:
    """Difference estimate and SYG standard error with a fixed independent coefficient.

    A coefficient fitted on the evaluation sample gives only an approximate SE.
    """
    indices = sample["indices"]
    inclusion = sample["inclusion"][indices]
    pair = sample["pair_inclusion"]
    predicted = X @ coef
    expanded = (scores - predicted[indices]) / inclusion
    estimate = predicted.mean() + expanded.sum() / X.shape[0]
    i, j = torch.triu_indices(indices.numel(), indices.numel(), offset=1, device=X.device)
    variance = -(((pair[i, j] - inclusion[i] * inclusion[j]) / pair[i, j])
                 * (expanded[i] - expanded[j]).square()).sum() / X.shape[0] ** 2
    return {"estimate": estimate, "variance": variance, "se": variance.clamp_min(0).sqrt()}


def _fractional_knapsack(s: torch.Tensor, costs: torch.Tensor, budget: float) -> torch.Tensor:
    z = torch.zeros_like(costs)
    rem = budget
    order = torch.argsort(s / costs, descending=True)
    for idx in order.tolist():
        if rem <= 0.0 or float(s[idx].item()) <= 0.0:
            break
        ci = float(costs[idx].item())
        if ci <= rem:
            z[idx] = 1.0
            rem -= ci
        else:
            z[idx] = rem / ci
            rem = 0.0
    return z


def select_subset_budget(
    X: torch.Tensor,
    costs: torch.Tensor,
    budget: float,
    *,
    ridge: float = 1.0,
    relax_iter: int = 500,
) -> dict[str, torch.Tensor | float | int]:
    """Select a cost-constrained logdet subset with a concave relaxation certificate (docs/P14_GATE.md §258).

    Uses the §258 (b) skip-variant density greedy versus best singleton and §258 (d) Frank-Wolfe
    fractional-knapsack upper bound. Float64 bounds are not outward-rounded certificates.
    """
    if (not isinstance(X, torch.Tensor) or X.ndim != 2 or min(X.shape) < 1
            or not X.is_floating_point() or not bool(torch.isfinite(X).all())):
        raise ValueError("X must be a finite 2-D floating-point tensor")
    m, r = int(X.shape[0]), int(X.shape[1])
    if (not isinstance(costs, torch.Tensor) or costs.dtype != torch.float64 or costs.shape != (m,)
            or not bool(torch.isfinite(costs).all()) or not bool((costs > 0.0).all())):
        raise ValueError("costs must be a finite positive float64 (m,) tensor")
    if (isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0.0 or budget != budget or budget == float("inf")
            or isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or ridge <= 0.0 or ridge != ridge or ridge == float("inf")
            or type(relax_iter) is not int or relax_iter < 1):
        raise ValueError("budget and ridge must be finite positive floats and relax_iter >= 1")

    Xf = X.to(dtype=torch.float64)
    dev, bud, lam = Xf.device, float(budget), float(ridge)
    eye_r = torch.eye(r, dtype=torch.float64, device=dev)
    H = eye_r / lam
    lev = Xf.square().sum(dim=1) / lam
    feasible = costs <= bud
    selected = ~feasible
    chosen, used = [], 0.0
    while True:
        avail = (~selected) & (used + costs <= bud)
        if not bool(avail.any()):
            break
        scores = (torch.log1p(lev.clamp_min(0.0)) / costs).masked_fill(~avail, float("-inf"))
        j = int(scores.argmax().item())
        chosen.append(j)
        selected[j] = True
        used += float(costs[j].item())
        xj = Xf[j]
        u = H @ xj
        denom = 1.0 + float((xj * u).sum().item())
        H = H - torch.outer(u, u) / denom
        lev = lev - (Xf @ u).square() / denom

    def _eval_f(idx: torch.Tensor) -> float:
        if idx.numel() == 0:
            return 0.0
        Xs = Xf[idx]
        A = eye_r + (Xs.T @ Xs) / lam
        return float(2.0 * torch.linalg.cholesky(0.5 * (A + A.T)).diagonal().log().sum().item())

    sub_g = torch.tensor(chosen, dtype=torch.long, device=dev)
    val_g = _eval_f(sub_g)
    single_vals = torch.log1p(Xf.square().sum(dim=1) / lam).masked_fill(~feasible, float("-inf"))
    best_i = int(single_vals.argmax().item())
    if bool(feasible.any()) and float(single_vals[best_i].item()) > val_g:
        subset, val, cost = torch.tensor([best_i], dtype=torch.long, device=dev), float(single_vals[best_i].item()), float(costs[best_i].item())
    else:
        subset, val, cost = sub_g.sort().values, val_g, used

    w = torch.zeros(m, dtype=torch.float64, device=dev)
    if subset.numel() > 0:
        w[subset] = 1.0
    upper, Xt = float("inf"), Xf.T
    for t in range(relax_iter):
        Aw = eye_r + ((Xt * w) @ Xf) / lam
        Lw = torch.linalg.cholesky(0.5 * (Aw + Aw.T))
        h_val = float(2.0 * Lw.diagonal().log().sum().item())
        s = torch.linalg.solve_triangular(Lw, Xt, upper=False).square().sum(dim=0) / lam
        z = _fractional_knapsack(s, costs, bud)
        u_val = h_val + float((s * (z - w)).sum().item())
        if u_val < upper:
            upper = u_val
        step = 2.0 / (t + 2.0)
        w = (1.0 - step) * w + step * z

    guarantee = 0.5 * (1.0 - 2.718281828459045**-1)
    return {
        "subset": subset,
        "value": float(val),
        "cost": float(cost),
        "upper": float(upper),
        "guarantee": guarantee,
        "gap": float(upper - val),
        "iterations": relax_iter,
    }


def _quota_oracle(s: torch.Tensor, groups: torch.Tensor, quotas: torch.Tensor, k: int) -> torch.Tensor:
    z = torch.zeros_like(s)
    chosen = torch.zeros(s.shape[0], dtype=torch.bool, device=s.device)
    total_q = 0
    for t in range(int(quotas.numel())):
        nt = int(quotas[t].item())
        if nt > 0:
            idx_t = torch.nonzero(groups == t, as_tuple=False).squeeze(1)
            pick = idx_t[torch.topk(s[idx_t], nt).indices]
            z[pick] = 1.0
            chosen[pick] = True
            total_q += nt
    rem = k - total_q
    if rem > 0:
        pick = torch.topk(s.masked_fill(chosen, float("-inf")), rem).indices
        z[pick] = 1.0
    return z


def select_subset_groups(
    X: torch.Tensor,
    k: int,
    groups: torch.Tensor,
    quotas: torch.Tensor,
    *,
    ridge: float = 1.0,
    relax_iter: int = 200,
) -> dict[str, torch.Tensor | float | int]:
    """Select a cardinality-k logdet subset meeting disjoint group quotas (docs/P14_GATE.md §259).

    Uses matroid greedy (§259 (a)-(b)) with the minimum of the §259 (b) a-posteriori prefix bound
    and the §259 (c) Frank-Wolfe concave relaxation bound. Float64 bounds are not outward-rounded.
    """
    if (not isinstance(X, torch.Tensor) or X.ndim != 2 or min(X.shape) < 1
            or not X.is_floating_point() or not bool(torch.isfinite(X).all())):
        raise ValueError("X must be a finite 2-D floating-point tensor")
    m, r = int(X.shape[0]), int(X.shape[1])
    if (not isinstance(groups, torch.Tensor) or groups.dtype != torch.int64 or groups.shape != (m,)
            or not isinstance(quotas, torch.Tensor) or quotas.dtype != torch.int64 or quotas.ndim != 1
            or bool((groups < -1).any()) or bool((groups >= quotas.numel()).any()) or bool((quotas < 0).any())):
        raise ValueError("groups must be int64 (m,) in {-1..T-1} and quotas int64 (T,) >= 0")
    if (type(k) is not int or k < 0 or k > m
            or isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or ridge <= 0.0 or ridge != ridge or ridge == float("inf")
            or type(relax_iter) is not int or relax_iter < 1):
        raise ValueError("invalid k, ridge, or relax_iter")
    n_groups, n_req = int(quotas.numel()), int(quotas.sum().item())
    if n_req > k or any(int(quotas[t].item()) > int((groups == t).sum().item()) for t in range(n_groups)):
        raise ValueError("infeasible quotas")

    Xf = X.to(dtype=torch.float64)
    dev, lam, b = Xf.device, float(ridge), k - n_req
    eye_r = torch.eye(r, dtype=torch.float64, device=dev)
    H, lev = eye_r / lam, Xf.square().sum(dim=1) / lam
    selected = torch.zeros(m, dtype=torch.bool, device=dev)
    counts = torch.zeros(n_groups, dtype=torch.int64, device=dev)
    chosen, excess, f_cur, u_best = [], 0, 0.0, float("inf")

    for _ in range(k):
        deltas = torch.log1p(lev.clamp_min(0.0)).masked_fill(selected, 0.0)
        u_best = min(u_best, f_cur + float((_quota_oracle(deltas, groups, quotas, k) * deltas).sum().item()))
        avail = ~selected if excess < b else ((~selected) & (groups >= 0) & (counts < quotas)[groups.clamp_min(0)])
        j = int(deltas.masked_fill(~avail, float("-inf")).argmax().item())
        chosen.append(j)
        selected[j] = True
        f_cur += float(deltas[j].item())
        g = int(groups[j].item())
        if g < 0:
            excess += 1
        else:
            excess += int(int(counts[g].item()) >= int(quotas[g].item()))
            counts[g] += 1
        xj = Xf[j]
        u = H @ xj
        denom = 1.0 + float((xj * u).sum().item())
        H = H - torch.outer(u, u) / denom
        lev = lev - (Xf @ u).square() / denom

    deltas = torch.log1p(lev.clamp_min(0.0)).masked_fill(selected, 0.0)
    u_best = min(u_best, f_cur + float((_quota_oracle(deltas, groups, quotas, k) * deltas).sum().item()))
    subset = torch.tensor(chosen, dtype=torch.int64, device=dev).sort().values
    val = 0.0 if k == 0 else float(2.0 * torch.linalg.cholesky(0.5 * ((A := eye_r + (Xf[subset].T @ Xf[subset]) / lam) + A.T)).diagonal().log().sum().item())

    w = torch.zeros(m, dtype=torch.float64, device=dev)
    if k > 0:
        w[subset] = 1.0
    Xt = Xf.T
    for t in range(relax_iter):
        Aw = eye_r + ((Xt * w) @ Xf) / lam
        Lw = torch.linalg.cholesky(0.5 * (Aw + Aw.T))
        s = torch.linalg.solve_triangular(Lw, Xt, upper=False).square().sum(dim=0) / lam
        z = _quota_oracle(s, groups, quotas, k)
        u_best = min(u_best, float(2.0 * Lw.diagonal().log().sum().item()) + float((s * (z - w)).sum().item()))
        step = 2.0 / (t + 2.0)
        w = (1.0 - step) * w + step * z

    return {"subset": subset, "value": float(val), "upper": float(u_best), "guarantee": 0.5, "gap": float(u_best - val), "counts": counts}


def select_subset_greedy(
    X: torch.Tensor, k: int, *, ridge: float = 1.0, method: str = "lazy", eta: float = 0.1,
    groups: torch.Tensor | None = None, quotas: torch.Tensor | None = None, generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor | float | int | str]:
    """Select a size-k logdet subset via plain, lazy, or stochastic greedy with §263 certificates (float64, not outward-rounded)."""
    if (not isinstance(X, torch.Tensor) or X.ndim != 2 or min(X.shape) < 1
            or not X.is_floating_point() or not bool(torch.isfinite(X).all())):
        raise ValueError("X must be a finite 2-D floating-point tensor")
    m, r = int(X.shape[0]), int(X.shape[1])
    if (type(k) is not int or k < 0 or k > m
            or isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or ridge <= 0.0 or ridge != ridge or ridge == float("inf")
            or method not in ("plain", "lazy", "stochastic")
            or isinstance(eta, bool) or not isinstance(eta, (int, float)) or not (0.0 < float(eta) < 1.0)):
        raise ValueError("invalid k, ridge, method, or eta")
    has_matroid = groups is not None or quotas is not None
    if has_matroid:
        if method == "stochastic":
            raise ValueError("stochastic greedy supports cardinality constraints only")
        if (not isinstance(groups, torch.Tensor) or groups.dtype != torch.int64 or groups.shape != (m,)
                or not isinstance(quotas, torch.Tensor) or quotas.dtype != torch.int64 or quotas.ndim != 1
                or bool((groups < -1).any()) or bool((groups >= quotas.numel()).any()) or bool((quotas < 0).any())):
            raise ValueError("groups must be int64 (m,) in {-1..T-1} and quotas int64 (T,) >= 0")
        n_groups, n_req = int(quotas.numel()), int(quotas.sum().item())
        if n_req > k or any(int(quotas[t].item()) > int((groups == t).sum().item()) for t in range(n_groups)):
            raise ValueError("infeasible quotas")

    Xf = X.to(dtype=torch.float64)
    dev, lam = Xf.device, float(ridge)
    eye_r = torch.eye(r, dtype=torch.float64, device=dev)
    H, selected, chosen, evaluations = eye_r / lam, torch.zeros(m, dtype=torch.bool, device=dev), [], 0
    if has_matroid:
        b, counts, excess, g_clamped = k - n_req, torch.zeros(n_groups, dtype=torch.int64, device=dev), 0, groups.clamp_min(0)

    def _add(j: int, u: torch.Tensor) -> None:
        nonlocal H, excess
        chosen.append(j)
        selected[j] = True
        H = H - torch.outer(u, u) / (1.0 + float((Xf[j] * u).sum().item()))
        if has_matroid:
            g = int(groups[j].item())
            if g < 0:
                excess += 1
            else:
                excess += int(int(counts[g].item()) >= int(quotas[g].item()))
                counts[g] += 1

    if method == "plain":
        lev = Xf.square().sum(dim=1) / lam
        for _ in range(k):
            avail = ~selected if (not has_matroid or excess < b) else ((~selected) & (groups >= 0) & (counts < quotas)[g_clamped])
            evaluations += int(avail.sum().item())
            j = int(torch.log1p(lev.clamp_min(0.0)).masked_fill(~avail, float("-inf")).argmax().item())
            u = H @ Xf[j]
            denom = 1.0 + float((Xf[j] * u).sum().item())
            _add(j, u)
            lev = lev - (Xf @ u).square() / denom
    elif method == "lazy":
        U, evaluations, active = torch.log1p((Xf.square().sum(dim=1) / lam).clamp_min(0.0)), m, torch.ones(m, dtype=torch.bool, device=dev)
        for _ in range(k):
            if has_matroid and excess >= b:
                active = active & (groups >= 0) & (counts < quotas)[g_clamped]
            while True:
                j = int(U.masked_fill(~active, float("-inf")).argmax().item())
                u = H @ Xf[j]
                dj = float(torch.log1p((Xf[j] * u).sum().clamp_min(0.0)).item())
                evaluations += 1
                U[j] = dj
                other = active.clone()
                other[j] = False
                if not bool(other.any()):
                    break
                best_other = int(U.masked_fill(~other, float("-inf")).argmax().item())
                u_other = float(U[best_other].item())
                if dj > u_other or (dj == u_other and j < best_other):
                    break
            active[j] = False
            _add(j, u)
    else:
        s_base = 0 if k == 0 else int(torch.ceil(torch.tensor((m / k) * float(-torch.tensor(float(eta)).log().item()))).item())
        for _ in range(k):
            rem = torch.nonzero(~selected, as_tuple=False).squeeze(1)
            s_t = min(int(rem.numel()), s_base)
            cand = rem[torch.randperm(int(rem.numel()), generator=generator, device=dev)[:s_t]]
            deltas = torch.log1p(((Xf[cand] @ H) * Xf[cand]).sum(dim=1).clamp_min(0.0))
            evaluations += s_t
            j = int(cand[int(deltas.argmax().item())].item())
            _add(j, H @ Xf[j])

    subset = torch.tensor(chosen, dtype=torch.int64, device=dev)
    objective = 0.0 if k == 0 else float(2.0 * torch.linalg.cholesky(0.5 * ((A := eye_r + (Xf[subset].T @ Xf[subset]) / lam) + A.T)).diagonal().log().sum().item())

    def _cert_upper(scores: torch.Tensor) -> float:
        n_rem = min(k, m - int(subset.numel()))
        top_sum = 0.0 if n_rem == 0 else float(torch.topk(scores.masked_fill(selected, float("-inf")), n_rem).values.sum().item())
        if not has_matroid:
            return objective + top_sum
        s_clean = scores.masked_fill(selected, 0.0)
        return objective + min(top_sum, float((s_clean * _quota_oracle(s_clean, groups, quotas, k)).sum().item()))

    upper = _cert_upper(torch.log1p(((Xf @ H) * Xf).sum(dim=1).clamp_min(0.0)).masked_fill(selected, 0.0))
    res: dict[str, torch.Tensor | float | int | str] = {
        "subset": subset, "objective": objective, "upper": upper, "gap": upper - objective,
        "evaluations": evaluations, "method": method,
    }
    if method == "lazy":
        res["upper_stale"] = _cert_upper(U)
    return res
