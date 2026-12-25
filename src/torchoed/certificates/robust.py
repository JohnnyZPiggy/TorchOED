"""Finite-scenario maximin certificate evaluation (P3 gate §161)."""
from collections.abc import Callable
import torch

from ..criteria import a_optimality, d_optimality, i_optimality
from ..operators.information import (
    _sensitivities_f32_a,
    _sensitivities_f32_apriori,
    weighted_information,
)


def _maximin_evaluate(
    F, weights, criterion, B, lam, local, bounds, *, scan="float64", infos=None, return_infos=False,
):
    K, _, p = F.shape
    if scan == "float32":
        values, sensitivities, lowers, uppers, H_list = [], [], [], [], []
        for X in F:
            M = weighted_information(X, weights, max_elements=max(1_000_000, X.numel()))
            H_list.append(torch.cholesky_inverse(torch.linalg.cholesky(M)))
            values.append(d_optimality(M) if criterion == "D" else -a_optimality(M))
            if criterion == "D":
                r32 = _sensitivities_f32_apriori(X, M)
                q_k, lo_k, hi_k = r32["d"], r32["lower"], r32["upper"]
            else:
                r32 = _sensitivities_f32_a(X, M)
                q_k, c_a = r32["a"], r32["coefficient"]
                if not (0.0 <= c_a < 1.0):
                    lo_k = torch.zeros_like(q_k)
                    hi_k = torch.full_like(q_k, float("inf"))
                else:
                    lo_k = (q_k * (1.0 - c_a)).clamp_min(0.0)
                    hi_k = q_k * (1.0 + c_a)
            sensitivities.append(q_k)
            lowers.append(lo_k)
            uppers.append(hi_k)
        values = torch.stack(values)
        # Holds float32-derived q (float64) off S* and exact float64 sensitivities on S*.
        sensitivity = torch.stack(sensitivities)
        c = lam / p if criterion == "D" else lam / local
        eps_sum = 2.0 * K * (2.0 ** -53)
        Lw = (c[:, None] * torch.stack(lowers)).sum(0) * (1.0 - eps_sum)
        Hw = (c[:, None] * torch.stack(uppers)).sum(0) * (1.0 + eps_sum)
        S_star = torch.nonzero(Hw >= Lw.max()).flatten()
        for j in range(K):
            Xs = F[j, S_star]
            R = Xs @ H_list[j]
            sensitivity[j, S_star] = (Xs * R).sum(1) if criterion == "D" else (R * R).sum(1)
        max_weighted = (c[:, None] * sensitivity[:, S_star]).sum(0).max()
        if criterion == "D":
            low = ((values - local + p * bounds.log()) / p).min()
            high = (lam * (values - local) / p).sum() + max_weighted.log()
            worst, ratio = low.exp(), (low - high).exp()
        else:
            T = (values / (bounds * local)).max()
            cost = (lam * values / local).sum()
            worst, ratio = 1 / T, cost.square() / max_weighted / T
        return sensitivity, dict(
            worst_efficiency_lower=float(worst), ratio_bound=float(ratio),
            scenario_values=values, local_values=local, local_bounds=bounds,
            lam=lam, scan_candidates=int(S_star.numel()),
        )
    values, sensitivities, Ms, Hs = [], [], [], []
    for j, X in enumerate(F):
        C = B[j] if criterion == "I" else torch.eye(p, dtype=F.dtype, device=F.device)
        M = weighted_information(X, weights, max_elements=max(1_000_000, X.numel())) if infos is None else infos[j]
        H = torch.cholesky_inverse(torch.linalg.cholesky(M))
        Ms.append(M)
        Hs.append(H)
        values.append(d_optimality(M) if criterion == "D" else
                      -a_optimality(M) if criterion == "A" else -i_optimality(M, C))
        R = X @ H
        sensitivities.append((X*R).sum(1) if criterion == "D" else (R*(R@C)).sum(1))
    values = torch.stack(values)
    sensitivity = torch.stack(sensitivities)
    if criterion == "D":
        low = ((values-local+p*bounds.log())/p).min()
        high = (lam*(values-local)/p).sum() + ((lam[:, None]*sensitivity/p).sum(0).max()).log()
        worst, ratio = low.exp(), (low-high).exp()
    else:
        T = (values/(bounds*local)).max()
        cost = (lam*values/local).sum()
        S = (lam[:, None]*sensitivity/local[:, None]).sum(0).max()
        worst, ratio = 1/T, cost.square()/S/T
    out = dict(
        worst_efficiency_lower=float(worst), ratio_bound=float(ratio),
        scenario_values=values, local_values=local, local_bounds=bounds, lam=lam,
    )
    if return_infos:
        out["infos"] = torch.stack(Ms)
        out["inverses"] = torch.stack(Hs)
    return sensitivity, out


def _maximin_screen(
    sens: torch.Tensor, values: torch.Tensor, local: torch.Tensor,
    bounds: torch.Tensor, lam: torch.Tensor, p: int,
) -> torch.Tensor:
    """Safe candidate screening for finite-scenario standardized maximin D (§299 (f))."""
    v_minus = (values - local + p * bounds.log()) / p
    v_plus = (values - local) / p
    L = v_minus.min()
    q = (lam[:, None] * sens).sum(0).max() / p
    g = ((lam * v_plus).sum() + q.log() - L).clamp_min(0.0)
    t = sens.amax(1)
    log_d = p * L + local - values
    log_a = log_d + (p - 1) * torch.log((p - 1) / t) if p > 1 else log_d
    pos = lam > 0
    if bool(pos.any()):
        s = p * g / lam[pos]
        lo = -s - 1.0
        hi = torch.zeros_like(s)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            ge = (torch.exp(mid) - 1.0 - mid) >= s
            lo = torch.where(ge, mid, lo)
            hi = torch.where(ge, hi, mid)
        log_a = log_a.clone()
        log_a[pos] = torch.maximum(log_a[pos], q.log() + lo)
    a = log_a.exp()
    return (sens / a[:, None]).amax(0) < p * (1.0 - 1e-12)


def _maximin_screen_a_ev(
    sens: torch.Tensor, values: torch.Tensor, local: torch.Tensor,
    bounds: torch.Tensor, lam: torch.Tensor, L: torch.Tensor, H: torch.Tensor,
) -> torch.Tensor:
    """Safe candidate screening from eigenvalue bounds L, H (§302 (f), §323 (d), §327 (d))."""
    if bool((L <= 0).any()):
        return torch.zeros(sens.shape[1], dtype=torch.bool, device=sens.device)
    U, t = local, values
    C = (lam * t / U).sum()
    S = ((lam / U)[:, None] * sens).sum(0).max()
    T = (t / (bounds * U)).max()
    r = S / C
    G = (T - C * C / S).clamp_min(0.0)
    kappa = H / L
    h = torch.zeros_like(lam)
    B = torch.full_like(lam, float("inf"))
    c_cent = torch.full_like(lam, float("inf"))
    pos = lam > 0
    if bool(pos.any()):
        z = r * U[pos] * H[pos] * G / lam[pos]
        fin = torch.isfinite(z)
        hp = torch.zeros_like(z)
        zf = z[fin]
        hp[fin] = 2.0 / (2.0 + zf + torch.sqrt(zf * (zf + 4.0)))
        h[pos] = hp
        sk = torch.sqrt(kappa[pos])
        Bp = torch.full_like(z, float("inf"))
        pos_h = fin & (hp > 0)
        Bp[pos_h] = sk[pos_h] * (1.0 / hp[pos_h] - 1.0)
        B[pos] = Bp
        cp = torch.full_like(z, float("inf"))
        e = 0.5 * torch.sqrt(zf) * torch.sqrt(zf + 4.0)
        u = 1.0 + 0.5 * zf
        cp[fin] = ((u + sk[fin] * e) / r).square()
        c_cent[pos] = cp
    tuh = T * U * H
    alpha = torch.maximum(1.0 / tuh, r * h)
    c = torch.minimum(torch.minimum(kappa / (alpha * alpha), (1.0 + B).square() / (r * r)), tuh * tuh)
    c = torch.minimum(c, c_cent)
    d = torch.maximum(bounds * U, t * h / r)
    return ((c / d)[:, None] * sens).amax(0) < 1.0 - 1e-12


def _maximin_screen_a(
    sens: torch.Tensor, values: torch.Tensor, local: torch.Tensor,
    bounds: torch.Tensor, lam: torch.Tensor, M: torch.Tensor,
) -> torch.Tensor:
    """Safe candidate screening for finite-scenario standardized maximin A (§302 (f))."""
    ev = torch.linalg.eigvalsh(M)
    return _maximin_screen_a_ev(sens, values, local, bounds, lam, ev[:, 0], ev[:, -1])


def _maximin_screen_i(
    sens: torch.Tensor, values: torch.Tensor, local: torch.Tensor,
    bounds: torch.Tensor, lam: torch.Tensor, M: torch.Tensor, B: torch.Tensor,
) -> torch.Tensor:
    """Safe candidate screening for finite-scenario standardized maximin I (§323 (d))."""
    evM = torch.linalg.eigvalsh(M)
    evB = torch.linalg.eigvalsh(B)
    if bool((evB[:, 0] <= 0).any()) or bool((evM[:, 0] <= 0).any()):
        return torch.zeros(sens.shape[1], dtype=torch.bool, device=sens.device)
    L = evM[:, 0] / evB[:, -1]
    H = evM[:, -1] / evB[:, 0]
    return _maximin_screen_a_ev(sens, values, local, bounds, lam, L, H)


def _maximin_screen_lev(sens, values, local, bounds, lam, lev) -> torch.Tensor:
    """Safe candidate screening for maximin A/I by leverage (§332 (b))."""
    C = (lam * values / local).sum()
    S = ((lam / local)[:, None] * sens).sum(0).max()
    T = (values / (bounds * local)).max()
    Bl = C * C / S
    G = (T - Bl).clamp_min(0.0)
    first = (sens / (bounds * local)[:, None]).amax(0).sqrt()
    thr = Bl.sqrt() * (1.0 - 1e-12)
    idx = torch.nonzero(first < thr).flatten()
    mask = torch.zeros_like(first, dtype=torch.bool)
    if idx.numel() > 0:
        mask[idx] = first[idx] + (G * lev(idx).amax(0)).sqrt() < thr
    return mask


def _maximin_weight_bounds(
    criterion: str, sens: torch.Tensor, values: torch.Tensor, local: torch.Tensor,
    bounds: torch.Tensor, lam: torch.Tensor, ratio_bound: float | torch.Tensor, p: int,
) -> torch.Tensor:
    """Upper bounds eps_i >= w*_i on every maximin optimum (§303 (a))."""
    inf = torch.full((sens.shape[1],), float("inf"), dtype=sens.dtype, device=sens.device)
    if criterion == "D":
        s = (lam[:, None] * sens).sum(0)
        pq = s.max()
        g = (-torch.as_tensor(ratio_bound, dtype=sens.dtype, device=sens.device).log()).clamp_min(0.0)
        denom = (pq - s).clamp_min(1e-300)
        return torch.where(s < pq, pq * (-torch.expm1(-g)) / denom, inf)
    U, t = local, values
    C = (lam * t / U).sum()
    s = ((lam / U)[:, None] * sens).sum(0)
    S = s.max()
    T = (t / (bounds * U)).max()
    r = S / C
    G = (T - C * C / S).clamp_min(0.0)
    denom = (S - s).clamp_min(1e-300)
    return torch.where(s < S, (r * r * G / denom).clamp(max=1.0), inf)


def _maximin_deletion_gamma(
    eps_R: torch.Tensor, d_R: torch.Tensor, a: torch.Tensor,
) -> torch.Tensor:
    """Certified deletion factor gamma for removing candidates R (§303 (b)/(e))."""
    if eps_R.numel() == 0:
        return torch.ones((), dtype=d_R.dtype, device=d_R.device)
    e = eps_R.clamp(max=1.0)
    E = e.sum()
    if bool(E >= 1.0):
        return torch.zeros((), dtype=d_R.dtype, device=d_R.device)
    c = d_R / a[:, None]
    B = (c * e).sum(-1)
    L = ((c - 1.0).clamp_min(0.0) * e).sum(-1)
    return torch.maximum(1.0 - B, 1.0 - L / (1.0 - E)).clamp(0.0, 1.0).min()


_U64 = 2.0 ** -53
# Uniform rounding allowance: covers gamma_n for n <= 9 000 ops per formula (K <= 100, p <= 10).
_ROUND_OMEGA = 1e-12


def _gamma(n: int) -> float:
    return n * _U64 / (1.0 - n * _U64)


def _up(x):
    return x * (1.0 + _ROUND_OMEGA)


def _down(x):
    return x * (1.0 - _ROUND_OMEGA)


def _isfinite_f(x: float) -> bool:
    return x == x and x != float("inf") and x != float("-inf")


def _score_envelope(
    Ms: torch.Tensor, Hs: torch.Tensor, criterion: str,
    metrics: list[tuple[float, float] | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A posteriori score envelopes (l, h) for cholesky_inverse (§311 (a); omega=1e-12 covers n<=9000)."""
    p = Ms.shape[-1]
    g = _gamma(p)
    eye = torch.eye(p, dtype=Ms.dtype, device=Ms.device)
    r_hat = eye - Hs @ Ms
    r_rad = r_hat.abs() / (1.0 - _U64) + g * (Hs.abs() @ Ms.abs())
    e = _up(r_rad.flatten(-2).norm(dim=-1))
    norm_m = _up(Ms.flatten(-2).norm(dim=-1))
    norm_h = _up(Hs.flatten(-2).norm(dim=-1))
    denom = _down(1.0 - e)
    ok = torch.isfinite(e) & (e < 1.0) & (denom > 0.0) & torch.isfinite(norm_m) & torch.isfinite(norm_h)
    K = _up(norm_m * _up(norm_h / denom.clamp_min(1e-300)))
    rp = p ** 0.5
    b = _up(e + _up(_up(g * rp) * _up(_up(1.0 + e) * K)))
    if criterion == "A":
        l = _down(_down((1.0 - _U64) * (1.0 - g)) * _down((1.0 - b).clamp_min(0.0)).square())
        h = _up(_up((1.0 + _U64) * (1.0 + g)) * _up(1.0 + b).square())
    elif criterion == "I":
        K_sc = Ms.shape[0]
        if metrics is None:
            l = torch.zeros(K_sc, dtype=Ms.dtype, device=Ms.device)
            h = torch.full((K_sc,), float("inf"), dtype=Ms.dtype, device=Ms.device)
            return l, h
        g_i = _up(p * _U64 / _down(1.0 - p * _U64))
        c_list = []
        mbad = torch.zeros(K_sc, dtype=torch.bool, device=Ms.device)
        for k in range(K_sc):
            mk = metrics[k]
            if mk is None or not (_isfinite_f(mk[0]) and _isfinite_f(mk[1]) and mk[0] > 0.0 and mk[1] > 0.0):
                c_list.append(0.0)
                mbad[k] = True
            else:
                c_list.append(float(_up((_up(mk[0] / mk[1])) ** 0.5)))
        c = Ms.new_tensor(c_list)
        beta = _up(c * b)
        d = _up(_up(_up(2.0 * g_i + g_i * g_i) * rp) * _up(c.square()))
        l = _down(_down(_down(1.0 - _U64) * _down(1.0 - d)) * _down((1.0 - beta).clamp_min(0.0)).square())
        h = _up(_up(_up(1.0 + _U64) * _up(1.0 + d)) * _up(1.0 + beta).square())
        ok = ok & ~mbad & torch.isfinite(c) & torch.isfinite(beta) & torch.isfinite(d) & (beta < 1.0) & (d < 1.0)
    else:
        d1 = _up(K.clamp_min(0.0).sqrt() * _up(b + _up(g * _up(1.0 + b))))
        d2 = _up(K * _up(e + _up(_up(_up(1.0 + e) * rp) * _up(2.0 * g + g * g))))
        d = torch.minimum(d1, d2)
        l = _down(1.0 - d)
        h = _up(1.0 + d)
    bad = ~ok | ~torch.isfinite(l) | ~torch.isfinite(h) | (l <= 0.0)
    l = torch.where(bad, torch.zeros_like(l), l)
    h = torch.where(bad, torch.full_like(h, float("inf")), h)
    return l, h


def _spd_test(A_mid: torch.Tensor, A_rad: torch.Tensor) -> bool:
    """Certified positive-definiteness test on an interval matrix (§311 (b); omega=1e-12)."""
    p = A_mid.shape[-1]
    g = _gamma(p)
    C, info = torch.linalg.cholesky_ex(A_mid)
    if int(info.item()) != 0 or not bool(torch.isfinite(C).all()):
        return False
    eye = torch.eye(p, dtype=A_mid.dtype, device=A_mid.device)
    Y = torch.linalg.solve_triangular(C, eye, upper=False)
    if not bool(torch.isfinite(Y).all()):
        return False
    q = _up(((eye - Y @ C).abs() / (1.0 - _U64) + g * (Y.abs() @ C.abs())).norm())
    qf = float(q)
    if not _isfinite_f(qf) or qf >= 1.0:
        return False
    V = _up(_up(Y.norm()) / _down(1.0 - qf))
    r_cc = A_mid - C @ C.mT
    e_cc = _up((r_cc.abs() / (1.0 - _U64) + g * (C.abs() @ C.abs().mT)).norm())
    E = float(_up(e_cc + _up(A_rad.norm())))
    bound = float(_down(1.0 / _up(V * V)))
    return _isfinite_f(E) and _isfinite_f(bound) and E < bound


def _certified_rho(M: torch.Tensor, N: torch.Tensor, criterion: str) -> torch.Tensor | None:
    """Certified upper step factors rho_bar >= rho per scenario (§311 (c); omega=1e-12)."""
    K, p, _ = M.shape
    gp, g2, gp2 = _gamma(p), _gamma(2), _gamma(p + 2)
    eye = torch.eye(p, dtype=M.dtype, device=M.device)
    rhos: list[float] = []
    for k in range(K):
        Mk, Nk = M[k], N[k]
        found = None
        if criterion == "D":
            Lc, info = torch.linalg.cholesky_ex(Mk)
            if int(info.item()) != 0:
                return None
            X = torch.linalg.solve_triangular(Lc, Nk, upper=False)
            C = torch.linalg.solve_triangular(Lc, X.mT, upper=False).mT
            lam0 = float(torch.linalg.eigvalsh(0.5 * (C + C.mT))[0])
            if not _isfinite_f(lam0) or lam0 <= 0.0:
                return None
            for eps in (1e-9, 1e-6):
                t = lam0 * (1.0 - eps)
                if t > 0.0 and _spd_test(Nk - t * Mk, g2 * (Nk.abs() + t * Mk.abs())):
                    found = _up(1.0 / t)
                    break
        else:
            Ln, info = torch.linalg.cholesky_ex(Nk)
            if int(info.item()) != 0:
                return None
            Yn = torch.cholesky_inverse(Ln)
            qn = float(_up(((eye - Yn @ Nk).abs() / (1.0 - _U64) + gp * (Yn.abs() @ Nk.abs())).norm()))
            if not _isfinite_f(qn) or qn >= 1.0:
                return None
            hn = _up(_up(Yn.norm()) / _down(1.0 - qn))
            X = torch.cholesky_solve(Mk, Ln)
            rmnx = _up(((Mk - Nk @ X).abs() / (1.0 - _U64) + gp * (Nk.abs() @ X.abs())).norm())
            s_hat = float(torch.linalg.svdvals(X)[0])
            if not _isfinite_f(s_hat) or s_hat < 0.0:
                return None
            xtx = X.mT @ X
            xa2 = X.abs().mT @ X.abs()
            for eps in (1e-9, 1e-6):
                s = s_hat * (1.0 + eps)
                s2 = s * s
                if _spd_test(s2 * eye - xtx, gp2 * (s2 * eye + xa2)):
                    found = float(_up(_up(s + _up(hn * rmnx)).square()))
                    break
        if found is None or not _isfinite_f(found):
            return None
        rhos.append(found)
    return M.new_tensor(rhos)


def _certified_b_metric(B: torch.Tensor) -> tuple[float, float] | None:
    """Certified metric bounds (b >= ||B||_2, l <= lambda_min(B)) for I (§319 (c))."""
    if not bool(torch.isfinite(B).all()):
        return None
    p = B.shape[-1]
    eye = torch.eye(p, dtype=B.dtype, device=B.device)
    b = float(_up(B.norm()))
    if not _isfinite_f(b) or b <= 0.0:
        return None
    lam_hat = float(torch.linalg.eigvalsh(0.5 * (B + B.mT))[0])
    l = lam_hat * (1.0 - 1e-6)
    if not _isfinite_f(l) or l <= 0.0:
        return None
    if not _spd_test(B - l * eye, _gamma(2) * (B.abs() + l * eye)):
        return None
    return b, l


def _certified_rho_i(
    M_prev: torch.Tensor, M: torch.Tensor, B: torch.Tensor, b: float, l: float,
) -> float:
    """Certified Cholesky-free I step factor rho_bar_I >= rho_I (§319 (b)-(d))."""
    if not (_isfinite_f(b) and _isfinite_f(l) and b > 0.0 and l > 0.0):
        return float("inf")
    p = M.shape[-1]
    gp, g2, gp3 = _gamma(p), _gamma(2), _gamma(2 * p + 3)
    eye = torch.eye(p, dtype=M.dtype, device=M.device)
    Lm, info = torch.linalg.cholesky_ex(M)
    if int(info.item()) != 0 or not bool(torch.isfinite(Lm).all()):
        return float("inf")
    Y = torch.cholesky_inverse(Lm)
    if not bool(torch.isfinite(Y).all()):
        return float("inf")
    Fr = float(_up(((eye - Y @ M).abs() / (1.0 - _U64) + gp * (Y.abs() @ M.abs())).norm()))
    if not _isfinite_f(Fr) or Fr >= 1.0:
        return float("inf")
    H = float(_up(_up(Y.norm()) / _down(1.0 - Fr)))
    D_hat = torch.cholesky_solve(M_prev, Lm)
    if not bool(torch.isfinite(D_hat).all()):
        return float("inf")
    R = float(_up(((M_prev - M @ D_hat).abs() / (1.0 - _U64) + gp * (M.abs() @ D_hat.abs())).norm()))
    e = float(_up(H * R))
    t = float(_up(float(_up(b / l)) ** 0.5 * e))
    if not _isfinite_f(t):
        return float("inf")
    G_hat = D_hat.mT @ (B @ D_hat)
    B_abs, D_abs = B.abs(), D_hat.abs()
    G_abs = D_abs.mT @ (B_abs @ D_abs)
    LB, info_b = torch.linalg.cholesky_ex(B)
    if int(info_b.item()) != 0 or not bool(torch.isfinite(LB).all()):
        return float("inf")
    Z = torch.linalg.solve_triangular(LB, G_hat, upper=False)
    S = torch.linalg.solve_triangular(LB, Z.mT, upper=False).mT
    if not bool(torch.isfinite(S).all()):
        return float("inf")
    q_hat = float(torch.linalg.eigvalsh(0.5 * (S + S.mT))[-1])
    if not _isfinite_f(q_hat) or q_hat <= 0.0:
        return float("inf")
    for eps in (1e-9, 1e-6):
        q = q_hat * (1.0 + eps)
        if q <= 0.0 or not _isfinite_f(q):
            continue
        A_hat = q * B - G_hat
        A_s = 0.5 * (A_hat + A_hat.mT)
        Delta = _up(gp3 * (q * B_abs + G_abs) + g2 * A_s.abs())
        if _spd_test(A_s, Delta):
            rho_bar = float(_up(_up(float(_up(q ** 0.5)) + t) ** 2))
            return rho_bar if _isfinite_f(rho_bar) else float("inf")
    return float("inf")


def _maximin_lazy_upper(
    s: torch.Tensor, Dm: torch.Tensor, lam: torch.Tensor, lam_new: torch.Tensor,
    M: torch.Tensor, N: torch.Tensor, criterion: str,
    l_anc: float | None = None, h_new: float | None = None,
    B: torch.Tensor | None = None, metrics: list[tuple[float, float] | None] | None = None,
) -> torch.Tensor | None:
    """Per-candidate upper bounds for lazy maximin scans (§310–§311, §324; omega=1e-12 covers n<=9000 ops)."""
    if l_anc is None or h_new is None:
        if criterion == "I":
            return None
        if criterion == "D":
            Lc = torch.linalg.cholesky(M)
            X = torch.linalg.solve_triangular(Lc, N, upper=False)
            C = torch.linalg.solve_triangular(Lc, X.mT, upper=False).mT
            rho = 1.0 / torch.linalg.eigvalsh(0.5 * (C + C.mT))[..., 0]
        else:
            rho = torch.linalg.svdvals(torch.linalg.solve(N, M))[..., 0].square()
        b = lam_new * rho
        cs = torch.stack((rho.new_zeros(()), rho.new_ones(()), rho.max()))
        es = (b[None, :] - cs[:, None] * lam[None, :]).clamp_min(0.0).sum(-1)
        u = torch.minimum(
            torch.minimum(cs[0] * s + es[0] * Dm, cs[1] * s + es[1] * Dm),
            cs[2] * s + es[2] * Dm,
        )
        return u * (1.0 + 1e-9)
    l_f, h_f = float(l_anc), float(h_new)
    if (
        not _isfinite_f(l_f) or l_f <= 0.0 or not _isfinite_f(h_f) or h_f <= 0.0
        or not bool(torch.isfinite(s).all()) or not bool(torch.isfinite(Dm).all())
        or bool((s < 0).any()) or bool((Dm < 0).any())
        or bool((lam < 0).any()) or bool((lam_new < 0).any())
    ):
        return None
    gK = _gamma(int(lam.numel()))
    denom_l = _down(_down(1.0 - gK) * l_f)
    if denom_l <= 0.0:
        return None
    if criterion == "I":
        if B is None or metrics is None or any(m is None for m in metrics):
            return None
        rho_list = [
            _certified_rho_i(M[k], N[k], B[k], metrics[k][0], metrics[k][1])
            for k in range(M.shape[0])
        ]
        if any(not _isfinite_f(r) for r in rho_list):
            return None
        rho = M.new_tensor(rho_list)
    else:
        rho = _certified_rho(M, N, criterion)
        if rho is None:
            return None
    S_i = _up(s / denom_l)
    D_i = _up(Dm / l_f)
    b = _up(lam_new * rho)
    cs = torch.stack((rho.new_zeros(()), rho.new_ones(()), rho.max()))
    es = _up((b[None, :] - _down(cs[:, None] * lam[None, :])).clamp_min(0.0).sum(-1))
    B_i = torch.minimum(
        torch.minimum(_up(_up(cs[0] * S_i) + _up(es[0] * D_i)),
                      _up(_up(cs[1] * S_i) + _up(es[1] * D_i))),
        _up(_up(cs[2] * S_i) + _up(es[2] * D_i)),
    )
    return _up(_up(_up(1.0 + gK) * h_f) * B_i)


def _assemble_information_explicit(
    X: torch.Tensor, w: torch.Tensor, b: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Blocked + balanced-tree information assembly and nonnegative sum envelope (§315 (a))."""
    m, p = X.shape
    q = (m + b - 1) // b
    pad = q * b - m
    G = w[:, None] * X
    Ga = G.abs()
    Xa = X.abs()
    if pad:
        z = X.new_zeros((pad, p))
        G = torch.cat((G, z), dim=0)
        X = torch.cat((X, z), dim=0)
        Ga = torch.cat((Ga, z), dim=0)
        Xa = torch.cat((Xa, z), dim=0)
    M_blk = torch.einsum("qbi,qbj->qij", G.view(q, b, p), X.view(q, b, p))
    H_blk = torch.einsum("qbi,qbj->qij", Ga.view(q, b, p), Xa.view(q, b, p))
    if q > 1:
        p2 = 1 << (q - 1).bit_length()
        if p2 > q:
            zp = X.new_zeros((p2 - q, p, p))
            M_blk = torch.cat((M_blk, zp), dim=0)
            H_blk = torch.cat((H_blk, zp), dim=0)
        while M_blk.shape[0] > 1:
            M_blk = M_blk[0::2] + M_blk[1::2]
            H_blk = H_blk[0::2] + H_blk[1::2]
    M_raw, H_raw = M_blk[0], H_blk[0]
    M_hat = torch.triu(M_raw) + torch.triu(M_raw, diagonal=1).mT
    H_hat = torch.triu(H_raw) + torch.triu(H_raw, diagonal=1).mT
    d = (b - 1) + (q - 1).bit_length()
    return M_hat, H_hat, d


def _maximin_ratio_certified_d(
    F: torch.Tensor, w: torch.Tensor, lam: torch.Tensor,
    local: torch.Tensor, bounds: torch.Tensor,
) -> float:
    """Certified D maximin ratio over all m candidates (§315 (b)–(d)).

    Uses uniform scalar rounding allowance omega=1e-12 and libm elementary bounds
    ``log_{up,down}(x) = log(x) +- 4u(1 + |log x|)`` and ``exp_down(y) = exp(y)(1 - 4u)``,
    assuming libm accuracy <= 1 ulp. Fails closed by returning 0.0.
    """
    def _sup(x: float) -> float:
        return x + _ROUND_OMEGA * abs(x)

    def _sdown(x: float) -> float:
        return x - _ROUND_OMEGA * abs(x)

    def _log_up(x: float) -> float:
        v = float(torch.log(torch.tensor(x, dtype=torch.float64)).item())
        return _sup(v + 4.0 * _U64 * (1.0 + abs(v)))

    def _log_down(x: float) -> float:
        v = float(torch.log(torch.tensor(x, dtype=torch.float64)).item())
        return _sdown(v - 4.0 * _U64 * (1.0 + abs(v)))

    def _exp_down(y: float) -> float:
        return float(torch.exp(torch.tensor(y, dtype=torch.float64)).item()) * (1.0 - 4.0 * _U64)

    K, m, p = F.shape
    if (
        K < 1 or m < 1 or p < 1
        or not bool(torch.isfinite(w).all()) or bool((w < 0).any())
        or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any())
        or not bool(torch.isfinite(local).all()) or not bool(torch.isfinite(bounds).all())
        or bool((bounds <= 0).any())
    ):
        return 0.0
    gp = _gamma(p)
    eye = torch.eye(p, dtype=F.dtype, device=F.device)
    g_vec = F.new_zeros((m,))
    nL = float("inf")
    dU_sum = 0.0
    for k in range(K):
        M_hat, H_hat, d = _assemble_information_explicit(F[k], w)
        gd2 = _gamma(d + 2)
        if not _isfinite_f(gd2) or gd2 >= 1.0:
            return 0.0
        eps_k = float(_up(gd2 * float(H_hat.norm()) / _down(1.0 - gd2)))
        L, info = torch.linalg.cholesky_ex(M_hat)
        if int(info.item()) != 0 or not bool(torch.isfinite(L).all()):
            return 0.0
        diag = torch.diagonal(L)
        if not bool(torch.isfinite(diag).all()) or bool((diag <= 0).any()):
            return 0.0
        H = torch.cholesky_inverse(L)
        if not bool(torch.isfinite(H).all()):
            return 0.0
        l_env, _ = _score_envelope(M_hat[None], H[None], "D")
        l_k = float(l_env[0])
        if not _isfinite_f(l_k) or l_k <= 0.0:
            return 0.0
        r_inv = (eye - H @ M_hat).abs() / (1.0 - _U64) + gp * (H.abs() @ M_hat.abs())
        e_k = float(_up(r_inv.norm()))
        if not _isfinite_f(e_k) or e_k >= 1.0:
            return 0.0
        J_k = float(_up(_up(float(H.norm())) / _down(1.0 - e_k)))
        r_ll = (M_hat - L @ L.mT).abs() / (1.0 - _U64) + gp * (L.abs() @ L.abs().mT)
        r_k = float(_up(r_ll.norm()))
        jr = float(_up(J_k * r_k))
        delta_k = float(_up(J_k * eps_k))
        if not _isfinite_f(jr) or jr >= 1.0 or not _isfinite_f(delta_k) or delta_k >= 1.0:
            return 0.0
        J_L = float(_up(J_k / _down(1.0 - jr)))
        delta_L = float(_up(J_L * _up(eps_k + r_k)))
        if not _isfinite_f(delta_L) or delta_L >= 1.0:
            return 0.0
        sl_down = 0.0
        sl_up = 0.0
        for dj in diag:
            df = float(dj)
            sl_down = _sdown(sl_down + _log_down(df))
            sl_up = _sup(sl_up + _log_up(df))
        c_k = float(local[k])
        b_k = float(bounds[k])
        vL_k = _sdown(_sdown(2.0 * sl_down + p * _log_down(1.0 - delta_L)) - c_k)
        vU_k = _sup(_sup(2.0 * sl_up + p * _log_up(1.0 + delta_L)) - c_k)
        nL = min(nL, _sdown(vL_k / p + _log_down(b_k)))
        dU_sum = _sup(dU_sum + _sup(float(lam[k]) * vU_k / p))
        x_hat = (F[k] * (F[k] @ H)).sum(dim=-1)
        denom_x = float(_down(l_k * _down(1.0 - delta_k)))
        if not _isfinite_f(denom_x) or denom_x <= 0.0 or not bool(torch.isfinite(x_hat).all()) or bool((x_hat < 0).any()):
            return 0.0
        g_vec = _up(g_vec + _up(float(lam[k]) * _up(x_hat / denom_x)))
    gU = float(_up(float(g_vec.max()) / p))
    if not _isfinite_f(gU) or gU <= 0.0:
        return 0.0
    dU = _sup(dU_sum + _log_up(gU))
    diff = _sdown(nL - dU)
    if not _isfinite_f(diff):
        return 0.0
    ratio = _exp_down(diff)
    return float(ratio) if _isfinite_f(ratio) and ratio > 0.0 else 0.0


def _maximin_ratio_certified_a(
    F: torch.Tensor, w: torch.Tensor, lam: torch.Tensor,
    local: torch.Tensor, bounds: torch.Tensor,
) -> float:
    """Certified A maximin ratio over all m candidates (§317 (a)–(d)).

    Scalars use omega=1e-12 allowance (_sup/_sdown); diagonal sum uses _gamma(p-1),
    k-reductions use _up/_down per step (trace route, symmetric H). Fails closed to 0.0.
    """
    def _sup(x: float) -> float:
        return x + _ROUND_OMEGA * abs(x)

    def _sdown(x: float) -> float:
        return x - _ROUND_OMEGA * abs(x)

    K, m, p = F.shape
    if (
        K < 1 or m < 1 or p < 1
        or not bool(torch.isfinite(w).all()) or bool((w < 0).any())
        or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any())
        or not bool(torch.isfinite(local).all()) or bool((local <= 0).any())
        or not bool(torch.isfinite(bounds).all()) or bool((bounds <= 0).any())
    ):
        return 0.0
    gp = _gamma(p)
    gp1 = _gamma(p - 1) if p > 1 else 0.0
    eye = torch.eye(p, dtype=F.dtype, device=F.device)
    cL_lo = 0.0
    sU_vec = F.new_zeros((m,))
    tU_hi = 0.0
    for k in range(K):
        M_hat, H_hat, d = _assemble_information_explicit(F[k], w)
        gd2 = _gamma(d + 2)
        if not _isfinite_f(gd2) or gd2 >= 1.0:
            return 0.0
        eps_k = float(_up(gd2 * float(H_hat.norm()) / _down(1.0 - gd2)))
        L, info = torch.linalg.cholesky_ex(M_hat)
        if int(info.item()) != 0 or not bool(torch.isfinite(L).all()):
            return 0.0
        H = torch.cholesky_inverse(L)
        if not bool(torch.isfinite(H).all()):
            return 0.0
        H = torch.triu(H) + torch.triu(H, 1).mT
        r_inv = (eye - H @ M_hat).abs() / (1.0 - _U64) + gp * (H.abs() @ M_hat.abs())
        e_k = float(_up(r_inv.norm()))
        if not _isfinite_f(e_k) or e_k >= 1.0:
            return 0.0
        J_k = float(_up(_up(float(H.norm())) / _down(1.0 - e_k)))
        delta_k = float(_up(J_k * eps_k))
        if not _isfinite_f(delta_k) or delta_k >= 1.0:
            return 0.0
        hd = torch.diagonal(H)
        t_val = float(hd.sum().item())
        b_tr = float(_up(gp1 * float(_up(hd.abs().sum().item()))))
        tL, tU = _sdown(t_val - b_tr), _sup(t_val + b_tr)
        if not _isfinite_f(tL) or not _isfinite_f(tU) or tL <= 0.0:
            return 0.0
        GL = float(_down(tL / _up(1.0 + e_k)))
        GU = float(_up(tU / _down(1.0 - e_k)))
        CL_k = float(_down(GL / _up(1.0 + delta_k)))
        CU_k = float(_up(GU / _down(1.0 - delta_k)))
        a_k, b_k, lam_k = float(local[k]), min(float(bounds[k]), 1.0), float(lam[k])
        ellL_k = _sdown(b_k * a_k)
        if not _isfinite_f(ellL_k) or ellL_k <= 0.0:
            return 0.0
        tU_hi = max(tU_hi, _sup(CU_k / ellL_k))
        if lam_k == 0.0:
            continue
        cL_lo = _sdown(cL_lo + _sdown(_sdown(lam_k * CL_k) / a_k))
        l_env, _ = _score_envelope(M_hat[None], H[None], "A")
        l_A = float(l_env[0])
        if not _isfinite_f(l_A) or l_A <= 0.0:
            return 0.0
        x_hat = (F[k] @ H).square().sum(dim=-1)
        if not bool(torch.isfinite(x_hat).all()) or bool((x_hat < 0).any()):
            return 0.0
        one_m_d = _down(1.0 - delta_k)
        denom_s = float(_down(l_A * _down(one_m_d * one_m_d)))
        if not _isfinite_f(denom_s) or denom_s <= 0.0:
            return 0.0
        sU_k = _up(x_hat / denom_s)
        sU_vec = _up(sU_vec + _up(lam_k * _up(sU_k / a_k)))
    max_sU = float(sU_vec.max().item())
    denU = _sup(max_sU * tU_hi)
    if not _isfinite_f(cL_lo) or not _isfinite_f(denU) or cL_lo <= 0.0 or denU <= 0.0:
        return 0.0
    ratio = _sdown(_sdown(cL_lo * cL_lo) / denU)
    if not _isfinite_f(ratio) or ratio <= 0.0:
        return 0.0
    return float(min(ratio, 1.0))


def _maximin_ratio_certified_i(
    F: torch.Tensor, B: torch.Tensor, w: torch.Tensor, lam: torch.Tensor,
    local: torch.Tensor, bounds: torch.Tensor,
) -> float:
    """Certified I maximin ratio over all m candidates (§322 (a)-(c)).

    Mirrors _maximin_ratio_certified_a with B-weighted trace and sensitivity enclosures.
    Fails closed to 0.0 on any invalid input or non-positive denominator.
    """
    def _sup(x: float) -> float:
        return x + _ROUND_OMEGA * abs(x)

    def _sdown(x: float) -> float:
        return x - _ROUND_OMEGA * abs(x)

    K, m, p = F.shape
    if (
        K < 1 or m < 1 or p < 1
        or B.shape != (K, p, p) or not bool(torch.isfinite(B).all())
        or not bool(torch.isfinite(w).all()) or bool((w < 0).any())
        or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any())
        or not bool(torch.isfinite(local).all()) or bool((local <= 0).any())
        or not bool(torch.isfinite(bounds).all()) or bool((bounds <= 0).any())
    ):
        return 0.0
    gp = _gamma(p)
    gp21 = _gamma(p * p + 1)
    eye = torch.eye(p, dtype=F.dtype, device=F.device)
    cL_lo = 0.0
    sU_vec = F.new_zeros((m,))
    tU_hi = 0.0
    for k in range(K):
        M_hat, H_hat, d = _assemble_information_explicit(F[k], w)
        gd2 = _gamma(d + 2)
        if not _isfinite_f(gd2) or gd2 >= 1.0:
            return 0.0
        eps_k = float(_up(gd2 * float(H_hat.norm()) / _down(1.0 - gd2)))
        L, info = torch.linalg.cholesky_ex(M_hat)
        if int(info.item()) != 0 or not bool(torch.isfinite(L).all()):
            return 0.0
        H = torch.cholesky_inverse(L)
        if not bool(torch.isfinite(H).all()):
            return 0.0
        H = torch.triu(H) + torch.triu(H, 1).mT
        r_inv = (eye - H @ M_hat).abs() / (1.0 - _U64) + gp * (H.abs() @ M_hat.abs())
        e_k = float(_up(r_inv.norm()))
        if not _isfinite_f(e_k) or e_k >= 1.0:
            return 0.0
        J_k = float(_up(_up(float(H.norm())) / _down(1.0 - e_k)))
        delta_k = float(_up(J_k * eps_k))
        if not _isfinite_f(delta_k) or delta_k >= 1.0:
            return 0.0
        Bk = B[k]
        metric = _certified_b_metric(Bk)
        if metric is None:
            return 0.0
        b_norm_k, _ = metric
        t_val = float((Bk * H.mT).sum().item())
        A_val = float(_up((Bk.abs() * H.mT.abs()).sum().item()))
        E_val = float(_up(gp21 * A_val))
        tL = max(0.0, _sdown(t_val - E_val))
        tU = _sup(t_val + E_val)
        d_hi = _up(_up(1.0 + e_k) * _up(1.0 + delta_k))
        d_lo = _down(_down(1.0 - e_k) * _down(1.0 - delta_k))
        if not (_isfinite_f(tL) and _isfinite_f(tU) and _isfinite_f(d_hi) and _isfinite_f(d_lo)
                and d_hi > 0.0 and d_lo > 0.0):
            return 0.0
        CL_k = float(_down(tL / d_hi))
        CU_k = float(_up(tU / d_lo))
        a_k, b_k, lam_k = float(local[k]), min(float(bounds[k]), 1.0), float(lam[k])
        ellL_k = _sdown(b_k * a_k)
        if not _isfinite_f(ellL_k) or ellL_k <= 0.0:
            return 0.0
        tU_hi = max(tU_hi, _sup(CU_k / ellL_k))
        if lam_k == 0.0:
            continue
        cL_lo = _sdown(cL_lo + _sdown(_sdown(lam_k * CL_k) / a_k))
        Fk = F[k]
        r = Fk @ H
        y = r @ Bk
        x = (y * r).sum(dim=-1)
        if not (bool(torch.isfinite(r).all()) and bool(torch.isfinite(y).all())
                and bool(torch.isfinite(x).all())):
            return 0.0
        d_vec = _up(gp * (Fk.abs() @ H.abs()))
        g_vec = _up(gp * (r.abs() @ Bk.abs()))
        E_x = _up((g_vec * r.abs()).sum(dim=-1) + _up(gp * (y.abs() * r.abs()).sum(dim=-1)))
        xU = _up(x + E_x)
        if not bool(torch.isfinite(xU).all()) or bool((xU < 0).any()):
            return 0.0
        F_norm = _up(Fk.norm(dim=-1))
        D_norm = _up(d_vec.norm(dim=-1))
        one_m_d = _down(1.0 - delta_k)
        if not _isfinite_f(one_m_d) or one_m_d <= 0.0:
            return 0.0
        err_factor = float(_up(e_k + _up(delta_k / one_m_d)))
        W_vec = _up(float(_up(b_norm_k ** 0.5)) * _up(D_norm + _up(_up(F_norm * J_k) * err_factor)))
        sU_k = _up(_up(_up(xU.sqrt()) + W_vec).square())
        if not bool(torch.isfinite(sU_k).all()):
            return 0.0
        sU_vec = _up(sU_vec + _up(lam_k * _up(sU_k / a_k)))
    max_sU = float(sU_vec.max().item())
    denU = _sup(max_sU * tU_hi)
    if not _isfinite_f(cL_lo) or not _isfinite_f(denU) or cL_lo <= 0.0 or denU <= 0.0:
        return 0.0
    ratio = _sdown(_sdown(cL_lo * cL_lo) / denU)
    if not _isfinite_f(ratio) or ratio <= 0.0:
        return 0.0
    return float(min(ratio, 1.0))


def box_lower_bound(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, *, q: torch.Tensor | None = None, b0: float | None = None,
) -> dict[str, float]:
    """Lower bound on inf_box l(w, theta) = (log det M(w, theta) - c(theta)) / p (§175–§176).

    Float64 bounds, not interval certificates; ``H`` is the caller's Hessian operator-norm bound.
    """
    if F0.ndim != 2 or F0.shape[0] < 1 or F0.shape[1] < 1 or F0.dtype != torch.float64 or not torch.isfinite(F0).all():
        raise ValueError("invalid box_lower_bound inputs")
    m, p = F0.shape
    dev = F0.device
    q_w = torch.full((m,), 1.0 / m, dtype=torch.float64, device=dev) if q is None else q
    bad = (
        J0.ndim != 3 or J0.shape[:2] != (m, p) or J0.shape[2] < 1 or J0.dtype != torch.float64 or J0.device != dev or not torch.isfinite(J0).all()
        or H.shape != (m,) or H.dtype != torch.float64 or H.device != dev or not torch.isfinite(H).all() or (H < 0).any().item()
        or weights.shape != (m,) or weights.dtype != torch.float64 or weights.device != dev or not torch.isfinite(weights).all() or (weights < 0).any().item() or abs(weights.sum().item() - 1.0) > 1e-12
        or half_widths.shape != (J0.shape[2],) or half_widths.dtype != torch.float64 or half_widths.device != dev or not torch.isfinite(half_widths).all() or (half_widths < 0).any().item()
        or q_w.shape != (m,) or q_w.dtype != torch.float64 or q_w.device != dev or not torch.isfinite(q_w).all() or (q_w < 0).any().item() or abs(q_w.sum().item() - 1.0) > 1e-12
        or (b0 is not None and not torch.isfinite(torch.tensor(float(b0), dtype=torch.float64)).item())
    )
    if bad:
        raise ValueError("invalid box_lower_bound inputs")
    Mw, Mq = F0.T @ (weights[:, None] * F0), F0.T @ (q_w[:, None] * F0)
    ew, Vw = torch.linalg.eigh(0.5 * (Mw + Mw.T))
    eq, Vq = torch.linalg.eigh(0.5 * (Mq + Mq.T))
    if ew[0].item() <= 0.0 or eq[0].item() <= 0.0:
        raise ValueError("invalid box_lower_bound inputs")
    r = half_widths.norm()
    e_i = torch.linalg.matrix_norm(J0, ord=2) * r + 0.5 * H * (r * r)
    rho_i = 2.0 * F0.norm(dim=-1) * e_i + e_i * e_i
    rho_w, rho, delta = (weights * rho_i).sum(), rho_i.max(), eq[0]
    D_lo = (ew - rho_w).log().sum().item() if (ew[0] > rho_w).item() else float("-inf")
    W = (Vw * ew.rsqrt()) @ Vw.T
    t_i = torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", W, J0), ord=2) * r + 0.5 * ew[0].rsqrt() * H * (r * r)
    g_norm = (F0 @ W).norm(dim=-1)
    s = (weights * t_i * t_i).sum().sqrt().item()
    eps = min((weights * (2.0 * g_norm * t_i + t_i * t_i)).sum().item(), 2.0 * s + s * s)
    N_rel = ew.log().sum().item() + p * torch.log1p(torch.tensor(-eps, dtype=torch.float64)).item() if eps < 1.0 else float("-inf")
    Q = (Vq * eq.rsqrt()) @ Vq.T
    tq_i = torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", Q, J0), ord=2) * r + 0.5 * eq[0].rsqrt() * H * (r * r)
    gq_norm = (F0 @ Q).norm(dim=-1)
    kappa = (2.0 * gq_norm * tq_i + tq_i * tq_i).max().item()
    b0_val = eq.log().sum().item() + p * ((gq_norm * gq_norm).max() / p).log().item() if b0 is None else float(b0)
    rd = (rho / delta).item()
    l1p = lambda v: torch.log1p(torch.tensor(v, dtype=torch.float64)).item()
    return {
        "lower": (max(N_rel, D_lo) - b0_val) / p - l1p(min(kappa, rd)),
        "relative": (N_rel - b0_val) / p - l1p(kappa),
        "absolute": (D_lo - b0_val) / p - l1p(rd),
        "epsilon": eps, "kappa": kappa, "b0": b0_val,
    }


def _poly_real_roots(coeffs: torch.Tensor) -> list[float]:
    c = coeffs.detach().to(dtype=torch.float64, device="cpu")
    scale = float(c.abs().max().item())
    if scale == 0.0:
        return []
    nz = (c.abs() > 1e-15 * scale).nonzero(as_tuple=False).flatten()
    deg = int(nz[-1].item())
    if deg < 1:
        return []
    monic = c[:deg] / c[deg]
    comp = torch.zeros((deg, deg), dtype=torch.float64)
    if deg > 1:
        comp[1:, :-1] = torch.eye(deg - 1, dtype=torch.float64)
    comp[:, -1] = -monic
    eig = torch.linalg.eigvals(comp)
    re, im = eig.real, eig.imag
    return [float(r) for r, i in zip(re.tolist(), im.tolist()) if abs(i) <= 1e-9 * (1.0 + abs(r))]


def box_hessian_bounds(
    model: str, x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor,
    *, metric: torch.Tensor | None = None,
) -> torch.Tensor:
    """Closed-form Hessian operator-norm bounds H_i (or metric H'_i, §204, §206, §281) over a box; float64 bounds (with 1+1e-8 margin for §281 log-parameter models paired with §281 (b) normalized features), not interval certificates."""
    d = {"michaelis_menten": 2, "emax": 3, "exp_decay": 2, "logistic": 2,
         "michaelis_menten_log": 2, "emax_log": 3, "exp_decay_log": 2}.get(model)
    bad = (
        d is None or x.ndim != 1 or x.shape[0] < 1 or x.dtype != torch.float64 or not torch.isfinite(x).all()
        or lower.shape != (d,) or lower.dtype != torch.float64 or lower.device != x.device or not torch.isfinite(lower).all()
        or upper.shape != (d,) or upper.dtype != torch.float64 or upper.device != x.device or not torch.isfinite(upper).all()
        or (lower > upper).any().item()
    )
    if bad:
        raise ValueError("invalid box_hessian_bounds inputs")
    if metric is not None:
        if (not isinstance(metric, torch.Tensor) or metric.shape != (d, d) or metric.dtype != torch.float64
                or metric.device != x.device or not bool(torch.isfinite(metric).all())
                or not torch.allclose(metric, metric.T, atol=1e-12, rtol=1e-12)
                or int(torch.linalg.cholesky_ex(0.5 * (metric + metric.T)).info.item()) != 0):
            raise ValueError(f"metric must be symmetric positive definite float64 ({d}, {d}) on x.device")
    if model in ("michaelis_menten_log", "emax_log", "exp_decay_log"):
        if (x < 0.0).any().item():
            raise ValueError("invalid box_hessian_bounds inputs")
        C2 = torch.eye(2, dtype=torch.float64, device=x.device) if metric is None else 0.5 * (metric[-2:, -2:] + metric[-2:, -2:].T)
        c11, c12, c22 = C2[0, 0], C2[0, 1], C2[1, 1]
        pos = x > 0.0
        if model in ("michaelis_menten_log", "emax_log"):
            t = lambda a: torch.tensor(a, dtype=torch.float64, device=x.device)
            p_c = (c11 * t([0, 0, 1, -6, 13, -12, 4, 0, 0])
                   + c12 * t([0, 0, -2, 20, -70, 112, -84, 24, 0])
                   + c22 * t([0, 0, 1, -14, 73, -180, 228, -144, 36]))
            roots = [r for r in _poly_real_roots(p_c[1:] * torch.arange(1, 9, dtype=torch.float64, device=x.device)) if 0.0 < r < 1.0]
            lx = torch.where(pos, x, torch.ones_like(x)).log()
            s_lo = torch.where(pos, torch.sigmoid(lx - upper[-1]), torch.zeros_like(x))
            s_hi = torch.where(pos, torch.sigmoid(lx - lower[-1]), torch.zeros_like(x))
            def eval_p(s):
                st = s * (1.0 - s)
                v1, v2 = st * (1.0 - 2.0 * s), -st * (1.0 - 6.0 * s + 6.0 * s * s)
                return c11 * v1 * v1 + 2.0 * c12 * v1 * v2 + c22 * v2 * v2
            best = torch.maximum(eval_p(s_lo), eval_p(s_hi))
            for r in roots:
                rt = torch.clamp(torch.full_like(x, r), s_lo, s_hi)
                best = torch.maximum(best, eval_p(rt))
        else:
            t = lambda a: torch.tensor(a, dtype=torch.float64, device=x.device)
            q_c = (c11 * t([0, 0, 1, -2, 1, 0, 0])
                   + c12 * t([0, 0, 2, -8, 8, -2, 0])
                   + c22 * t([0, 0, 1, -6, 11, -6, 1]))
            dq = torch.cat((q_c[1:] * torch.arange(1, 7, dtype=torch.float64, device=x.device), torch.zeros(1, dtype=torch.float64, device=x.device)))
            roots = [r for r in _poly_real_roots(dq - 2.0 * q_c) if r > 0.0]
            z_lo = torch.where(pos, (x * torch.exp(lower[-1])).clamp(max=350.0), torch.zeros_like(x))
            z_hi = torch.where(pos, (x * torch.exp(upper[-1])).clamp(max=350.0), torch.zeros_like(x))
            def eval_q(z):
                ez = torch.where(z >= 350.0, torch.zeros_like(z), torch.exp(-z))
                u1, u2 = ez * (z * (z - 1.0)), ez * (-z * (1.0 - 3.0 * z + z * z))
                return c11 * u1 * u1 + 2.0 * c12 * u1 * u2 + c22 * u2 * u2
            best = torch.maximum(eval_q(z_lo), eval_q(z_hi))
            for r in roots:
                rt = torch.clamp(torch.full_like(x, r), z_lo, z_hi)
                best = torch.maximum(best, eval_q(rt))
        return torch.where(pos, torch.sqrt(best.clamp(min=0.0)) * (1.0 + 1e-8), torch.zeros_like(x))
    if metric is not None:
        Cm = 0.5 * (metric + metric.T)
        if model in ("michaelis_menten", "emax"):
            k = 1 if model == "emax" else 0
            if (x < 0.0).any().item() or lower[k + 1].item() <= 0.0:
                raise ValueError("invalid box_hessian_bounds inputs")
            c11, c12, c22 = Cm[k, k], Cm[k, k + 1], Cm[k + 1, k + 1]
            P = c11 + 2.0 * c22
            z_lo, z_hi = lower[k + 1] + x, upper[k + 1] + x
            best = torch.zeros_like(x)
            for a in (lower[k], upper[k]):
                r = 3.0 * a
                Q, R = -2.0 * c12 * r, c22 * (r * r)
                f2 = lambda z: (4.0 * x * x / (z**6)) * (P + Q / z + R / (z * z))
                best = torch.maximum(best, torch.maximum(f2(z_lo), f2(z_hi)))
                disc = 49.0 * Q * Q - 192.0 * P * R
                if disc.item() >= 0.0:
                    sd = torch.sqrt(disc)
                    for rt in ((-7.0 * Q - sd) / (12.0 * P), (-7.0 * Q + sd) / (12.0 * P)):
                        inside = (rt > z_lo) & (rt < z_hi)
                        z_ev = torch.where(inside, rt, z_lo)
                        best = torch.where(inside, torch.maximum(best, f2(z_ev)), best)
            return torch.sqrt(best.clamp(min=0.0))
        if model == "exp_decay":
            if (x < 0.0).any().item():
                raise ValueError("invalid box_hessian_bounds inputs")
            c11, c12, c22 = Cm[0, 0], Cm[0, 1], Cm[1, 1]
            P = c11 + 2.0 * c22
            x2 = x * x
            fac = (x2 * x2) * torch.exp(-2.0 * lower[1] * x)
            vals = [fac * (P - 2.0 * c12 * a * x + c22 * (a * a) * x2) for a in (lower[0], upper[0])]
            return torch.sqrt(torch.maximum(vals[0], vals[1]).clamp(min=0.0))
        scale = (1.0 + x * x) * torch.sqrt((Cm[0, 0] + 2.0 * Cm[0, 1] * x + Cm[1, 1] * x * x).clamp(min=0.0))
    elif model in ("michaelis_menten", "emax"):
        k = 1 if model == "emax" else 0
        if (x < 0.0).any().item() or lower[k + 1].item() <= 0.0:
            raise ValueError("invalid box_hessian_bounds inputs")
        bx = lower[k + 1] + x
        C, D = 2.0 * x / (bx**3), 6.0 * x * torch.maximum(lower[k].abs(), upper[k].abs()) / (bx**4)
        return torch.sqrt(3.0 * C * C + D * D)
    elif model == "exp_decay":
        if (x < 0.0).any().item():
            raise ValueError("invalid box_hessian_bounds inputs")
        eb = torch.exp(-lower[1] * x)
        C, D = (x * x) * eb, torch.maximum(lower[0].abs(), upper[0].abs()) * (x**3) * eb
        return torch.sqrt(3.0 * C * C + D * D)
    else:
        scale = (1.0 + x * x) ** 1.5
    z_lo = lower[0] + torch.minimum(lower[1] * x, upper[1] * x)
    z_hi = upper[0] + torch.maximum(lower[1] * x, upper[1] * x)
    z_min = torch.where((z_lo <= 0.0) & (z_hi >= 0.0), torch.zeros_like(z_lo), torch.minimum(z_lo.abs(), z_hi.abs()))
    z_max = torch.maximum(z_lo.abs(), z_hi.abs())
    s_max, s_min = torch.exp(-0.5 * z_min) / (1.0 + torch.exp(-z_min)), torch.exp(-0.5 * z_max) / (1.0 + torch.exp(-z_max))
    s2 = lambda s: (s * (1.0 - 8.0 * s * s)).abs() * 0.25
    sc = 24.0**-0.5
    best = torch.maximum(s2(s_min), s2(s_max))
    best = torch.where((s_min <= sc) & (sc <= s_max), torch.maximum(best, torch.full_like(best, abs(sc * (1.0 - 8.0 * sc * sc)) * 0.25)), best)
    return scale * best


def _box_d_cubic(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, hessians0: torch.Tensor, hessian_lipschitz: torch.Tensor,
    ew: torch.Tensor, Vw: torch.Tensor,
) -> float:
    """Cubic-remainder D-box lower bound on inf_B l(w, theta) (P9 gate §316)."""
    d = half_widths.numel()
    p = F0.shape[1]
    R = half_widths.norm()
    R2 = R * R
    R3 = R2 * R
    W = (Vw * ew.rsqrt()) @ Vw.T
    W_norm = ew[0].rsqrt()
    a = F0 @ W
    WJ = torch.einsum("pq,mqd->mpd", W, J0)
    u = a.norm(dim=-1)
    v = torch.linalg.matrix_norm(WJ, ord=2)
    z = 0.5 * W_norm * H
    t = W_norm * hessian_lipschitz / 6.0
    G = (weights * (2.0 * u * v + (v * v + 2.0 * u * z) * R + 2.0 * v * z * R2 + z * z * R3)).sum()
    D = (weights * (2.0 * u * t + 2.0 * v * z + z * z * R)).sum()
    eta = G * R
    if eta.item() >= 1.0:
        return float("-inf")

    def _lin_quad(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bh = torch.einsum("mpd,d->mp", WJ, h)
        qh = 0.5 * torch.einsum("pq,mqjk,j,k->mp", W, hessians0, h, h)
        ab = torch.einsum("m,mp,mq->pq", weights, a, bh)
        Ah = ab + ab.T
        aq = torch.einsum("m,mp,mq->pq", weights, a, qh)
        Bh = torch.einsum("m,mp,mq->pq", weights, bh, bh) + aq + aq.T
        aA = a @ Ah
        lin = 2.0 * (a * bh).sum(dim=-1) - (aA * a).sum(dim=-1)
        quad = (
            (bh * bh).sum(dim=-1)
            + 2.0 * (a * qh).sum(dim=-1)
            - 2.0 * (bh * aA).sum(dim=-1)
            + (aA * aA).sum(dim=-1)
            - ((a @ Bh) * a).sum(dim=-1)
        )
        return lin, quad

    if d == 1:
        b1 = WJ[:, :, 0]
        q1 = 0.5 * (hessians0[:, :, 0, 0] @ W)
        ab1 = torch.einsum("m,mp,mq->pq", weights, a, b1)
        A1 = ab1 + ab1.T
        aq1 = torch.einsum("m,mp,mq->pq", weights, a, q1)
        B1 = torch.einsum("m,mp,mq->pq", weights, b1, b1) + aq1 + aq1.T
        l_c = torch.linalg.matrix_norm(A1, ord=2)
        m_c = torch.linalg.matrix_norm(B1, ord=2)
        V2 = torch.linalg.matrix_norm(A1 @ A1 - B1, ord=2)
    else:
        l_c = (2.0 * weights * u * v).sum()
        m_c = (weights * (v * v + 2.0 * u * z)).sum()
        V2 = l_c * l_c + m_c

    n = m_c + D * R
    K = D + n * (G + l_c) + G.pow(3) / (1.0 - eta)

    x0 = a.square().sum(dim=-1)
    eye = torch.eye(d, dtype=F0.dtype, device=F0.device)
    beta = F0.new_empty((F0.shape[0], d))
    S = F0.new_empty((F0.shape[0], d, d))
    for j in range(d):
        lin_j, quad_j = _lin_quad(eye[j])
        beta[:, j] = lin_j
        S[:, j, j] = quad_j
    for j in range(d):
        for k in range(j + 1, d):
            _, quad_jk = _lin_quad(eye[j] + eye[k])
            off_jk = 0.5 * (quad_jk - S[:, j, j] - S[:, k, k])
            S[:, j, k] = off_jk
            S[:, k, j] = off_jk

    Pbar = u + v * R + z * R2
    U = torch.stack((u, v, z), dim=-1)
    V = torch.stack((torch.ones_like(l_c), l_c, V2))
    rem = torch.zeros_like(u)
    for j in range(3):
        for k in range(3):
            for s in range(3):
                if j + k + s >= 3:
                    rem = rem + U[:, j] * V[k] * U[:, s] * R.pow(j + k + s - 3)
    T = K * Pbar.square() + t * (2.0 * Pbar + t * R3) / (1.0 - eta) + rem

    if d == 1:
        r0 = half_widths[0]
        b0 = beta[:, 0]
        s0 = S[:, 0, 0]
        max_P = torch.maximum(x0 - b0 * r0 + s0 * r0 * r0, x0 + b0 * r0 + s0 * r0 * r0)
        h_star = torch.where(s0 < 0.0, -b0 / (2.0 * s0), torch.zeros_like(s0))
        valid = (s0 < 0.0) & (h_star.abs() <= r0)
        max_P = torch.where(valid, torch.maximum(max_P, x0 + b0 * h_star + s0 * h_star * h_star), max_P)
    else:
        lin = (beta.abs() * half_widths[None, :]).sum(dim=-1)
        r2 = half_widths.square()
        diag_S = S.diagonal(dim1=-2, dim2=-1)
        off = (
            (S.abs() * torch.outer(half_widths, half_widths)[None, :, :]).sum(dim=(-1, -2))
            - (diag_S.abs() * r2[None, :]).sum(dim=-1)
        )
        q_box = (diag_S.clamp_min(0.0) * r2[None, :]).sum(dim=-1) + off
        q_eig = torch.linalg.eigvalsh(S)[:, -1].clamp_min(0.0) * R2
        max_P = x0 + lin + torch.minimum(q_box, q_eig)

    X = (max_P + T * R3).max().clamp_min(float(p))
    return float(-torch.log(X / float(p)).item())


def box_affine_bound(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, *, M0: torch.Tensor | None = None, whiten: bool = False,
    hessian_metric: Callable[[torch.Tensor], torch.Tensor] | None = None,
    hessians0: torch.Tensor | None = None,
    hessian_lipschitz: torch.Tensor | None = None,
) -> dict[str, float]:
    """Piecewise-affine second-order box lower bound on inf_B l(w, theta) (P9 gate §197 (b)-(d), §202, §204, §316).

    Float64 bounds, not interval certificates; valid for any symmetric positive definite M0 (§197 (c)).
    With ``whiten=True`` (§202), ``hessian_metric`` supplies the §204 metric bound H'(C) instead of ||W|| H.
    With ``hessians0`` and ``hessian_lipschitz``, also evaluates the §316 cubic-remainder bound.
    """
    if (hessians0 is None) != (hessian_lipschitz is None):
        raise ValueError("hessians0 and hessian_lipschitz must both be provided or both omitted")
    if hessian_metric is not None and not whiten:
        raise ValueError("hessian_metric requires whiten=True")
    if F0.ndim != 2 or F0.shape[0] < 1 or F0.shape[1] < 1 or F0.dtype != torch.float64 or not torch.isfinite(F0).all():
        raise ValueError("invalid box_affine_bound inputs")
    m, p = F0.shape
    dev = F0.device
    if (J0.ndim != 3 or J0.shape[:2] != (m, p) or J0.shape[2] < 1 or J0.dtype != torch.float64 or J0.device != dev or not torch.isfinite(J0).all()
            or H.shape != (m,) or H.dtype != torch.float64 or H.device != dev or not torch.isfinite(H).all() or (H < 0).any().item()
            or weights.shape != (m,) or weights.dtype != torch.float64 or weights.device != dev or not torch.isfinite(weights).all() or (weights < 0).any().item() or abs(weights.sum().item() - 1.0) > 1e-12
            or half_widths.shape != (J0.shape[2],) or half_widths.dtype != torch.float64 or half_widths.device != dev or not torch.isfinite(half_widths).all() or (half_widths < 0).any().item()):
        raise ValueError("invalid box_affine_bound inputs")
    if hessians0 is not None:
        assert hessian_lipschitz is not None
        d = J0.shape[2]
        if (hessians0.shape != (m, p, d, d) or hessians0.dtype != torch.float64 or hessians0.device != dev or not torch.isfinite(hessians0).all()
                or hessian_lipschitz.shape != (m,) or hessian_lipschitz.dtype != torch.float64 or hessian_lipschitz.device != dev or not torch.isfinite(hessian_lipschitz).all() or (hessian_lipschitz < 0).any().item()):
            raise ValueError("invalid box_affine_bound cubic inputs")
    Mw = F0.T @ (weights[:, None] * F0)
    ew, Vw = torch.linalg.eigh(0.5 * (Mw + Mw.T))
    if ew[0].item() <= 0.0:
        raise ValueError("invalid box_affine_bound inputs")
    if M0 is None:
        from ..approximate import approximate_design
        v = approximate_design(F0, "D", tol=1e-12)["weights"]
        M0_mat = F0.T @ (v[:, None] * F0)
    else:
        if (M0.shape != (p, p) or M0.dtype != torch.float64 or M0.device != dev
                or not torch.isfinite(M0).all() or not torch.allclose(M0, M0.T, atol=1e-12, rtol=1e-12)):
            raise ValueError("M0 must be symmetric positive definite float64 (p, p)")
        M0_mat = M0
    e0, V0 = torch.linalg.eigh(0.5 * (M0_mat + M0_mat.T))
    if e0[0].item() <= 0.0:
        raise ValueError("M0 must be symmetric positive definite float64 (p, p)")
    R = half_widths.norm()
    Mw_inv, A = (Vw / ew) @ Vw.T, (V0 / e0) @ V0.T
    if whiten:
        W, W0 = (Vw * ew.rsqrt()) @ Vw.T, (V0 * e0.rsqrt()) @ V0.T
        if hessian_metric is None:
            H_num, H_den = H * ew[0].rsqrt(), H * e0[0].rsqrt()
        else:
            H_num = hessian_metric(0.5 * (Mw_inv + Mw_inv.T))
            H_den = hessian_metric(0.5 * (A + A.T))
            for Hm in (H_num, H_den):
                if Hm.shape != (m,) or not bool(torch.isfinite(Hm).all()) or bool((Hm < 0.0).any()):
                    raise ValueError("hessian_metric must return finite non-negative shape (m,)")
        F_i, J_i = (F0 @ W).norm(dim=-1), torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", W, J0), ord=2)
        e_i = J_i * R + 0.5 * H_num * (R * R)
        B_i, C_i, E_i = F_i + e_i, J_i + H_num * R, 2.0 * F_i * e_i + e_i * e_i
        mu = (1.0 - (weights * E_i).sum()).item()
        F_d, J_d = (F0 @ W0).norm(dim=-1), torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", W0, J0), ord=2)
        e_d = J_d * R + 0.5 * H_den * (R * R)
        K2 = ((J_d + H_den * R) ** 2 + (F_d + e_d) * H_den).max().item()
    else:
        F_i, J_i, H_num = F0.norm(dim=-1), torch.linalg.matrix_norm(J0, ord=2), H
        e_i = J_i * R + 0.5 * H_num * (R * R)
        B_i, C_i, E_i = F_i + e_i, J_i + H_num * R, 2.0 * F_i * e_i + e_i * e_i
        mu = (ew[0] - (weights * E_i).sum()).item()
        K2 = ((C_i * C_i + B_i * H_num).max() / e0[0]).item()
    g_w = 2.0 * torch.einsum("i,ia,ab,ibj->j", weights, F0, Mw_inv, J0)
    a_i = ((F0 @ A) * F0).sum(dim=-1) - p
    b_ij = 2.0 * torch.einsum("ibj,ba,ia->ij", J0, A, F0)
    diff = g_w[None, :] - b_ij
    affine_raw = (-a_i - (diff.abs() * half_widths[None, :]).sum(dim=-1)).min().item()
    logdet_M0, logdet_Mw = e0.log().sum().item(), ew.log().sum().item()
    if mu > 0.0:
        P = 2.0 * (weights * B_i * C_i).sum().item()
        Q = 2.0 * (weights * (C_i * C_i + B_i * H_num)).sum().item()
        K1 = 0.5 * p * (Q / mu + (P * P) / (mu * mu))
        lower = (logdet_Mw - logdet_M0 + affine_raw - (K1 + K2) * (R.item() ** 2)) / p
    else:
        K1, lower = float("inf"), float("-inf")
    out = {"lower": float(lower), "mu": float(mu), "K1": float(K1), "K2": float(K2),
           "affine": float(affine_raw / p), "C": float(diff.norm(dim=-1).max().item() / p),
           "logdet_M0": float(logdet_M0)}
    if hessians0 is not None:
        assert hessian_lipschitz is not None
        lower_cubic = _box_d_cubic(F0, J0, H, weights, half_widths, hessians0, hessian_lipschitz, ew, Vw)
        out["lower_cubic"] = lower_cubic
        out["lower"] = max(out["lower"], lower_cubic)
    return out


def _tangent_dual(
    F0: torch.Tensor, J0: torch.Tensor, w_star: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Tangent dual (Z0, Zs) at centre A-optimum w_star (P9 gate §289 (a))."""
    S = torch.nonzero(w_star > 1e-9).flatten()
    s = int(S.numel())
    if s == 0:
        return None
    M0 = F0.T @ (w_star[:, None] * F0)
    e0, V0 = torch.linalg.eigh(0.5 * (M0 + M0.T))
    if e0[0].item() <= 0.0:
        return None
    Z0 = (V0 / e0) @ V0.T
    Z02 = (V0 / (e0 * e0)) @ V0.T
    Mdot_half = torch.einsum("i,ipj,iq->jpq", w_star, J0, F0)
    Mdot = Mdot_half + Mdot_half.transpose(-1, -2)
    FS, JS = F0[S], J0[S]
    H_mat = 2.0 * (FS @ Z0 @ FS.T) * (FS @ Z02 @ FS.T)
    FS_Z0, FS_Z02 = FS @ Z0, FS @ Z02
    G_mat = -2.0 * torch.einsum("ipj,ip->ij", JS, FS_Z02) + 2.0 * torch.einsum("ip,jpq,iq->ij", FS_Z0, Mdot, FS_Z02)
    B_mat = F0.new_zeros((s + 1, s + 1))
    B_mat[:s, :s] = H_mat
    B_mat[:s, s] = B_mat[s, :s] = 1.0
    cond = torch.linalg.cond(B_mat).item()
    if not (cond == cond and cond <= 1e12):
        return None
    rhs = F0.new_zeros((s + 1, J0.shape[2]))
    rhs[:s] = -G_mat
    try:
        sol = torch.linalg.solve(B_mat, rhs)
    except RuntimeError:
        return None
    dM = torch.einsum("ij,ip,iq->jpq", sol[:s], FS, FS) + Mdot
    Zs = -torch.einsum("ab,jbc,cd->jad", Z0, dM, Z0)
    return Z0, 0.5 * (Zs + Zs.transpose(-1, -2))


def _box_a_cubic(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, hessians0: torch.Tensor, hessian_lipschitz: torch.Tensor,
    P: torch.Tensor, W: torch.Tensor, tr_P: torch.Tensor, g: torch.Tensor,
    Z0: torch.Tensor, Zs: torch.Tensor,
) -> float:
    """Cubic-remainder A-box lower bound on inf_B log(Phi_A*(theta)/Phi_A(w, theta)) (§313)."""
    t = Z0.diagonal().sum()
    if t.item() <= 0.0:
        return float("-inf")
    u = Zs.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / t
    R = half_widths.norm()
    R2, R3 = R * R, R * R * R
    eta = u.norm() * R
    if eta.item() >= 1.0:
        return float("-inf")
    # (b) Trace constant in the normalised metric
    u_tilde_norm = (F0 @ W).norm(dim=-1)
    j_i = torch.linalg.matrix_norm(torch.einsum("pq,mqd->mpd", W, J0), ord=2)
    W_norm = torch.linalg.matrix_norm(W, ord=2)
    H_p = W_norm * H
    L_p = W_norm * hessian_lipschitz
    p_tr = u_tilde_norm + j_i * R + 0.5 * H_p * R2
    q_tr = j_i + H_p * R
    a1 = 2.0 * (weights * p_tr * q_tr).sum()
    a2 = 2.0 * (weights * (q_tr.square() + p_tr * H_p)).sum()
    a3 = 2.0 * (weights * (3.0 * q_tr * H_p + p_tr * L_p)).sum()
    delta = (1.0 - a1 * R).item()
    if delta <= 0.0:
        return float("-inf")
    a_c, b_c, d_c = a1 / delta, a2 / delta, a3 / delta
    K = (d_c + 9.0 * a_c * b_c + 14.0 * a_c.pow(3)) / 6.0
    # Centre Hessian V of F(h) = log tr M(w, c + h)^-1
    MJ_half = torch.einsum("m,mpd,mq->dpq", weights, J0, F0)
    M_j = MJ_half + MJ_half.transpose(-1, -2)
    PM_j = torch.einsum("ab,jbc->jac", P, M_j)
    t_mm = torch.einsum("jab,kbc,ca->jk", PM_j, PM_j, P)
    Mjk1 = torch.einsum("m,mpjk,mq->jkpq", weights, hessians0, F0)
    Mjk2 = torch.einsum("m,mpj,mqk->jkpq", weights, J0, J0)
    M_jk = (Mjk1 + Mjk1.transpose(-1, -2)) + (Mjk2 + Mjk2.transpose(-1, -2))
    t_mjk = torch.einsum("ab,jkba->jk", P @ P, M_jk)
    V = 0.5 * ((t_mm + t_mm.T - t_mjk) / tr_P - torch.outer(g, g))
    V = 0.5 * (V + V.T)
    # (a) Second-order-exact majorant for ||Z(h) f_i(c + h)||^2
    A_norm = torch.linalg.matrix_norm(Z0, ord=2)
    z_norm = torch.linalg.matrix_norm(Zs, ord=2).square().sum().sqrt()
    F_i = F0.norm(dim=-1)
    J_i = torch.linalg.matrix_norm(J0, ord=2)
    a_i = F0 @ Z0
    a_norm = a_i.norm(dim=-1)
    s_i = a_norm.square()
    B_i = A_norm * J_i + z_norm * F_i
    D_i = 0.5 * A_norm * H + z_norm * J_i
    E_i = A_norm * hessian_lipschitz / 6.0 + 0.5 * z_norm * H
    b = torch.einsum("pq,mqd->mpd", Z0, J0) + torch.einsum("dpq,mq->mpd", Zs, F0)
    beta = 2.0 * torch.einsum("mp,mpd->md", a_i, b)
    zj_jk = torch.einsum("mp,jpq,mqk->mjk", a_i, Zs, J0)
    S = (
        torch.einsum("mpj,mpk->mjk", b, b)
        + torch.einsum("mp,pq,mqjk->mjk", a_i, Z0, hessians0)
        + zj_jk + zj_jk.transpose(-1, -2)
    )
    S = 0.5 * (S + S.transpose(-1, -2))
    T_i = 2.0 * B_i * D_i + D_i.square() * R + 2.0 * (a_norm + B_i * R + D_i * R2) * E_i + E_i.square() * R3
    # (c) Combined bound
    d = half_widths.numel()
    Ctr = 2.0 * u.norm().pow(3) / (3.0 * (1.0 - eta).pow(3))
    base = 2.0 * t.log() - tr_P.log()
    uu = torch.outer(u, u)
    beta_norm = beta.norm(dim=-1)
    S_eig = torch.linalg.eigvalsh(S)
    S_norm = S_eig.abs().amax(dim=-1)
    sf_i = s_i + beta_norm * R + S_eig[:, -1].clamp_min(0.0) * R2 + T_i * R3

    def _qmin(l_vec: torch.Tensor, Q_mat: torch.Tensor) -> torch.Tensor:
        if d == 1:
            lv = l_vec[..., 0]
            qv = Q_mat[..., 0, 0]
            end = qv * R2 - lv.abs() * R
            quad = torch.where(
                (qv > 0.0) & (lv.abs() <= 2.0 * qv * R),
                -(lv * lv) / (4.0 * qv.clamp_min(1e-300)),
                end,
            )
            return torch.minimum(end, quad)
        lam_min = torch.linalg.eigvalsh(0.5 * (Q_mat + Q_mat.transpose(-1, -2)))[..., 0]
        return -(l_vec.abs() * half_widths).sum(dim=-1) + lam_min.clamp_max(0.0) * R2

    best = torch.full((F0.shape[0],), float("-inf"), dtype=F0.dtype, device=F0.device)
    m1 = s_i > 0.0
    if bool(m1.any()):
        s1 = s_i[m1]
        p1 = beta_norm[m1] / s1
        q1 = S_norm[m1] / s1
        k1 = T_i[m1] / s1
        J_c = k1 + p1 * (q1 + k1 * R) + 0.5 * (q1 + k1 * R).square() * R + (p1 + q1 * R + k1 * R2).pow(3) / 3.0
        bs1 = beta[m1] / s1[:, None]
        l1 = 2.0 * u[None, :] - bs1 - g[None, :]
        Q1 = -uu[None, :, :] - S[m1] / s1[:, None, None] + 0.5 * torch.einsum("mi,mj->mij", bs1, bs1) - V[None, :, :]
        best[m1] = base - s1.log() + _qmin(l1, Q1) - (Ctr + J_c + K) * R3
    m2 = sf_i > 0.0
    if bool(m2.any()):
        s2 = sf_i[m2]
        l2 = 2.0 * u[None, :] - beta[m2] / s2[:, None] - g[None, :]
        Q2 = -uu[None, :, :] - S[m2] / s2[:, None, None] - V[None, :, :]
        L2 = base - s2.log() - (s_i[m2] - s2) / s2 + _qmin(l2, Q2) - (Ctr + T_i[m2] / s2 + K) * R3
        best[m2] = torch.maximum(best[m2], L2)
    return float(best[m2].min().item()) if bool(m2.any()) else float("-inf")


def box_a_bound(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, *, reference_weights: torch.Tensor | None = None,
    second_order: bool = False,
    hessian_metric: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tangent_dual: bool = False,
    hessians0: torch.Tensor | None = None,
    hessian_lipschitz: torch.Tensor | None = None,
) -> dict[str, float]:
    """Lower bound on inf_B log eff_A(w, theta) = log(Phi*(theta) / Phi(w, theta)) (P9 gates §215, §285, §289, §313).

    Float64 bounds, not interval certificates; ``H`` is the caller's §185 Hessian operator-norm bound.
    With ``tangent_dual=True`` (requires ``second_order=True``), computes the §289 tangent-dual bound ``l_a_tangent``.
    With ``hessians0`` and ``hessian_lipschitz`` (requires ``tangent_dual=True``), also computes the §313 bound ``l_a_cubic``.
    """
    if hessian_metric is not None and not second_order:
        raise ValueError("hessian_metric requires second_order=True")
    if tangent_dual and not second_order:
        raise ValueError("tangent_dual requires second_order=True")
    has_cubic = hessians0 is not None or hessian_lipschitz is not None
    if has_cubic:
        if hessians0 is None or hessian_lipschitz is None:
            raise ValueError("hessians0 and hessian_lipschitz must both be provided")
        if not tangent_dual:
            raise ValueError("hessians0 and hessian_lipschitz require tangent_dual=True")
    if F0.ndim != 2 or F0.shape[0] < 1 or F0.shape[1] < 1 or F0.dtype != torch.float64 or not torch.isfinite(F0).all():
        raise ValueError("invalid box_a_bound inputs")
    m, p = F0.shape
    dev = F0.device
    bad = (
        J0.ndim != 3 or J0.shape[:2] != (m, p) or J0.shape[2] < 1 or J0.dtype != torch.float64 or J0.device != dev or not torch.isfinite(J0).all()
        or H.shape != (m,) or H.dtype != torch.float64 or H.device != dev or not torch.isfinite(H).all() or (H < 0).any().item()
        or weights.shape != (m,) or weights.dtype != torch.float64 or weights.device != dev or not torch.isfinite(weights).all() or (weights < 0).any().item() or abs(weights.sum().item() - 1.0) > 1e-12
        or half_widths.shape != (J0.shape[2],) or half_widths.dtype != torch.float64 or half_widths.device != dev or not torch.isfinite(half_widths).all() or (half_widths < 0).any().item()
        or (reference_weights is not None and (reference_weights.shape != (m,) or reference_weights.dtype != torch.float64 or reference_weights.device != dev or not torch.isfinite(reference_weights).all() or (reference_weights < 0).any().item() or abs(reference_weights.sum().item() - 1.0) > 1e-12))
    )
    if bad:
        raise ValueError("invalid box_a_bound inputs")
    if has_cubic:
        d = J0.shape[2]
        assert hessians0 is not None and hessian_lipschitz is not None
        if (
            hessians0.shape != (m, p, d, d) or hessians0.dtype != torch.float64 or hessians0.device != dev
            or not bool(torch.isfinite(hessians0).all())
            or hessian_lipschitz.shape != (m,) or hessian_lipschitz.dtype != torch.float64 or hessian_lipschitz.device != dev
            or not bool(torch.isfinite(hessian_lipschitz).all()) or bool((hessian_lipschitz < 0).any())
        ):
            raise ValueError("invalid cubic box_a_bound inputs")
    A = F0.T @ (weights[:, None] * F0)
    ew, Vw = torch.linalg.eigh(0.5 * (A + A.T))
    if ew[0].item() <= 0.0:
        raise ValueError("invalid box_a_bound inputs")
    F_i = F0.norm(dim=-1)
    J_i = torch.linalg.matrix_norm(J0, ord=2)
    R = half_widths.norm()
    e_i = J_i * R + 0.5 * H * (R * R)
    E = (weights * (2.0 * F_i * e_i + e_i * e_i)).sum().item()
    U1 = (1.0 / (ew - E)).sum().item() if ew[0].item() > E else float("inf")
    W = (Vw * ew.rsqrt()) @ Vw.T
    z_norm = (F0 @ W).norm(dim=-1)
    q_i = ew[0].rsqrt() * e_i
    eta = (weights * (2.0 * z_norm * q_i + q_i * q_i)).sum().item()
    U2 = (1.0 / ew).sum().item() / (1.0 - eta) if eta < 1.0 else float("inf")
    U = min(U1, U2)

    def _l1(w0: torch.Tensor) -> float:
        A0 = F0.T @ (w0[:, None] * F0)
        e0, V0 = torch.linalg.eigh(0.5 * (A0 + A0.T))
        if e0[0].item() <= 0.0:
            raise ValueError("reference_weights yields singular information matrix")
        Z = (V0 / e0) @ V0.T
        tr_Z = (1.0 / e0).sum()
        D = ((F0 @ Z).norm(dim=-1) + (1.0 / e0[0]) * e_i).pow(2).max()
        return ((tr_Z * tr_Z) / D).item()

    lower_self = _l1(weights)
    if reference_weights is None:
        from ..approximate import approximate_design
        ref_w = approximate_design(F0, "A", tol=1e-12)["weights"]
        assert isinstance(ref_w, torch.Tensor)
    else:
        ref_w = reference_weights
    lower_reference = _l1(ref_w)
    L2 = (p * p) / ((F_i + e_i).pow(2).max().item())
    L = max(lower_self, lower_reference, L2)
    l_a = (
        min(0.0, torch.tensor(L / U, dtype=torch.float64).log().item())
        if (U < float("inf") and L > 0.0)
        else float("-inf")
    )
    out = {
        "l_a": float(l_a), "upper": float(U), "lower": float(L),
        "lower_self": float(lower_self), "lower_reference": float(lower_reference),
        "E": float(E), "eta": float(eta),
    }
    if not second_order:
        return out
    A_inv = (Vw / ew) @ Vw.T
    Phi_c = (1.0 / ew).sum()
    u = F0 @ W
    D_mat = torch.einsum("pq,mqd->mpd", W, J0)
    H_W = hessian_metric(A_inv) if hessian_metric is not None else ew[0].rsqrt() * H
    t_i = torch.linalg.matrix_norm(D_mat, ord=2) + 0.5 * H_W * R
    C_s = (weights * (2.0 * z_norm * t_i + R * t_i * t_i)).sum()
    B_s = (weights * (z_norm * H_W + t_i * t_i)).sum()
    mu_s = (1.0 - R * C_s).item()
    if mu_s > 0.0:
        K1_s = (B_s + (C_s * C_s) / mu_s).item()
        g = -2.0 * torch.einsum("m,mp,mpd->d", weights, u @ (A_inv / Phi_c), D_mat)
        A_ref = F0.T @ (ref_w[:, None] * F0)
        er, Vr = torch.linalg.eigh(0.5 * (A_ref + A_ref.T))
        Z = (Vr / er) @ Vr.T
        tr_Z = (1.0 / er).sum()
        v = F0 @ Z
        v_norm = v.norm(dim=-1)
        a_vec = v_norm.square()
        a0 = a_vec.max()
        if a0.item() > 0.0:
            T_mat = torch.einsum("pq,mqd->mpd", Z, J0)
            b_vec = 2.0 * torch.einsum("mpd,mp->md", T_mat, v)
            H_Z = hessian_metric(Z @ Z) if hessian_metric is not None else (1.0 / er[0]) * H
            s_i = torch.linalg.matrix_norm(T_mat, ord=2) + 0.5 * H_Z * R
            k_i = v_norm * H_Z + s_i * s_i
            R2 = R * R
            term = (a0 - a_vec - k_i * R2) / a0 - ((g[None, :] + b_vec / a0).abs() * half_widths[None, :]).sum(dim=-1)
            L_A = (2.0 * tr_Z.log() - Phi_c.log() - a0.log() - K1_s * R2 + term.min()).item()
        else:
            L_A = float("-inf")
    else:
        K1_s, L_A = float("inf"), float("-inf")
    out["l_a_215"] = float(l_a)
    out["l_a_second_order"] = float(L_A)
    out["mu_second_order"] = float(mu_s)
    out["K1"] = float(K1_s)
    if not tangent_dual:
        out["l_a"] = float(min(0.0, max(l_a, L_A)))
        return out
    L_A2 = float("-inf")
    if mu_s > 0.0:
        if reference_weights is None:
            w_star = ref_w
        else:
            from ..approximate import approximate_design
            w_star = approximate_design(F0, "A", tol=1e-12)["weights"]
            assert isinstance(w_star, torch.Tensor)
        td = _tangent_dual(F0, J0, w_star)
        if td is not None:
            Z0, Zs = td
            t = Z0.diagonal().sum()
            z = Zs.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            z_norm = z.norm()
            delta = z_norm * R
            if delta.item() < t.item():
                Z0_norm = torch.linalg.matrix_norm(Z0, ord=2)
                d_Z = torch.linalg.matrix_norm(Zs, ord=2).square().sum().sqrt()
                a_i = F0 @ Z0
                a_norm = a_i.norm(dim=-1)
                Z0_J0 = torch.einsum("pq,mqd->mpd", Z0, J0)
                B_i = torch.linalg.matrix_norm(Z0_J0, ord=2) + d_Z * F_i
                E_i = d_Z * J_i + 0.5 * Z0_norm * H + 0.5 * R * d_Z * H
                Q_i = B_i.square() + 2.0 * (a_norm + B_i * R) * E_i + (E_i * R).square()
                beta = 2.0 * torch.einsum("mp,mpd->md", a_i, Z0_J0 + torch.einsum("dpq,mq->mpd", Zs, F0))
                R2 = R * R
                term2 = (t - a_norm.square() - Q_i * R2) / t - ((2.0 * z[None, :] / t - beta / t - g[None, :]).abs() * half_widths[None, :]).sum(dim=-1)
                L_A2 = (t.log() - Phi_c.log() - K1_s * R2 - (delta / (t - delta)).square() + term2.min()).item()
    out["l_a_tangent"] = float(L_A2)
    if not has_cubic:
        out["l_a"] = float(min(0.0, max(l_a, L_A, L_A2)))
        return out
    assert hessians0 is not None and hessian_lipschitz is not None
    L_A3 = float("-inf")
    if mu_s > 0.0 and td is not None:
        L_A3 = _box_a_cubic(
            F0, J0, H, weights, half_widths, hessians0, hessian_lipschitz,
            A_inv, W, Phi_c, g, td[0], td[1],
        )
    out["l_a_cubic"] = float(L_A3)
    out["l_a"] = float(min(0.0, max(l_a, L_A, L_A2, L_A3)))
    return out


def _minimum_efficiency(leaves, upper, argmin, physical, phi, leaf, tol, reference):
    best = min(leaves)
    while float(reference.new_tensor(upper).exp() - reference.new_tensor(best[0]).exp()) > tol:
        _, a, b, va, vb = best
        leaves.remove(best)
        mid = (a + b) / 2
        parameter = physical(mid)
        vm = phi(parameter)
        if vm < upper:
            upper, argmin = vm, float(parameter)
        leaves.append(leaf(a, mid, va, vm))
        leaves.append(leaf(mid, b, vm, vb))
        best = min(leaves)
    return dict(lower=float(reference.new_tensor(best[0]).exp()),
                upper=float(reference.new_tensor(upper).exp()), argmin=argmin, leaves=len(leaves))


def mm_efficiency_certificate(
    x: torch.Tensor, w: torch.Tensor, lo: float, hi: float, *,
    tol: float = 1e-6, coordinate: str = "log",
) -> dict[str, float | int]:
    """Minimum Michaelis–Menten D-efficiency (§234); float64 bound, not an outward-rounded interval certificate."""
    if (x.ndim != 1 or x.numel() < 2 or w.shape != x.shape
            or x.dtype != torch.float64 or w.dtype != torch.float64
            or not bool((x[1:] > x[:-1]).all()) or not bool(0 < x[0] and x[-1] <= 1)
            or not bool((w > 0).all()) or not abs(float(w.sum()) - 1) <= 1e-12):
        raise ValueError("require 0 < x[0] < ... < x[-1] <= 1 and positive probability weights")
    endpoints = x.new_tensor([lo, hi, tol])
    if (not bool(endpoints.isfinite().all()) or not 0 < lo < hi
            or not tol > 0 or coordinate not in ("log", "K")):
        raise ValueError("require 0 < lo < hi, tol > 0 and coordinate 'log' or 'K'")

    w = w.to(device=x.device)
    i, j = torch.triu_indices(x.numel(), x.numel(), offset=1, device=x.device)
    constants = w[i].log() + w[j].log() + 2 * (x[i].log() + x[j].log() + (x[j] - x[i]).log())

    def phi(K):
        logs = (K + x).log()
        logdet = torch.logsumexp(constants - 4 * (logs[i] + logs[j]), dim=0)
        return float(x.new_tensor(8).log() + K.log() + 3 * K.log1p() + logdet / 2)

    def pair_sum(v):
        return v[i] + v[j]

    def bound(s, t, phi_s, phi_t):
        a, b = x.new_tensor([s, t])
        if coordinate == "log":
            a, b = a.exp(), b.exp()
            z = torch.cat((x, x.new_ones(1)))
            ra, rb = a * z / (a + z).square(), b * z / (b + z).square()
            rlo = torch.minimum(ra, rb)
            rhi = torch.where((a <= z) & (z <= b), 0.25, torch.maximum(ra, rb))
            A = (-4 * pair_sum(b / (b + x))).min()
            C = (-4 * pair_sum(a / (a + x))).max()
            L, H = (-4 * pair_sum(rhi[:-1])).min(), (-4 * pair_sum(rlo[:-1])).max()
            Jlo, Jhi = -6 * rhi[-1], -6 * rlo[-1]
        else:
            inv_a, inv_b = (a + x).reciprocal(), (b + x).reciprocal()
            A, C = (-4 * pair_sum(inv_a)).min(), (-4 * pair_sum(inv_b)).max()
            L, H = (4 * pair_sum(inv_b.square())).min(), (4 * pair_sum(inv_a.square())).max()
            Jlo, Jhi = 2 / b.square() + 6 / (b + 1).square(), 2 / a.square() + 6 / (a + 1).square()
        curvature = float(torch.maximum((L - Jhi).abs(), (H + (C - A).square() / 4 - Jlo).abs())) / 2
        return min(phi_s, phi_t) - curvature * (t - s)**2 / 8

    a, b = (endpoints[:2].log().tolist() if coordinate == "log" else (lo, hi))
    va, vb = phi(endpoints[0]), phi(endpoints[1])
    upper, argmin = min((va, lo), (vb, hi))
    def physical(v):
        K = x.new_tensor(v)
        return K.exp() if coordinate == "log" else K

    def leaf(s, t, phi_s, phi_t):
        return bound(s, t, phi_s, phi_t), s, t, phi_s, phi_t

    return _minimum_efficiency([leaf(a, b, va, vb)], upper, argmin, physical, phi, leaf, tol, x)


def expdecay_efficiency_certificate(
    x: torch.Tensor, w: torch.Tensor, lo: float, hi: float, *,
    tol: float = 1e-6, coordinate: str = "b",
) -> dict[str, float | int]:
    """Minimum exponential-decay D-efficiency (§236), a float64 bound, not an outward-rounded interval certificate."""
    if (x.ndim != 1 or x.numel() < 2 or w.shape != x.shape
            or x.dtype != torch.float64 or w.dtype != torch.float64
            or not bool((x[1:] > x[:-1]).all()) or not bool(0 <= x[0] and x[-1] <= 1)
            or not bool((w > 0).all()) or not abs(float(w.sum()) - 1) <= 1e-12):
        raise ValueError("require 0 <= x[0] < ... < x[-1] <= 1 and positive probability weights")
    endpoints = x.new_tensor([lo, hi, tol])
    if (not bool(endpoints.isfinite().all()) or not 0 < lo < hi
            or not tol > 0 or coordinate not in ("b", "log")):
        raise ValueError("require 0 < lo < hi, tol > 0 and coordinate 'b' or 'log'")

    w = w.to(device=x.device)
    i, j = torch.triu_indices(x.numel(), x.numel(), offset=1, device=x.device)
    pair_sums = x[i] + x[j]
    log_constants = w[i].log() + w[j].log() + 2 * (x[j] - x[i]).log()
    s0, s1 = float(x[0] + x[1]), float(x[-2] + x[-1])
    spread_squared = (s1 - s0)**2

    def physical(v):
        b = x.new_tensor(v)
        return b.exp() if coordinate == "log" else b

    def phi(b):
        t_b = b.reciprocal().clamp_max(1)
        return float(torch.logsumexp(log_constants - 2 * b * pair_sums, dim=0) / 2
                     + (2 / t_b).log() + b * t_b)

    def leaf(s, t, phi_s, phi_t):
        a, h = float(physical(s)), float(physical(t))
        below = h <= 1
        if coordinate == "log":
            offset = int(below)
            curvature = max(abs(-h * s1 + offset * a), abs(-a * s0 + offset * h)) + h**2 * spread_squared
        else:
            curvature = spread_squared if below else max(spread_squared, a**-2)
        return min(phi_s, phi_t) - curvature * (t - s)**2 / 8, s, t, phi_s, phi_t

    points = [lo, 1., hi] if lo < 1 < hi else [lo, hi]
    values = [phi(x.new_tensor(b)) for b in points]
    upper, argmin = min(zip(values, points))
    coords = x.new_tensor(points).log().tolist() if coordinate == "log" else points
    leaves = [leaf(s, t, phi_s, phi_t)
              for s, t, phi_s, phi_t in zip(coords[:-1], coords[1:], values[:-1], values[1:])]
    return _minimum_efficiency(leaves, upper, argmin, physical, phi, leaf, tol, x)
