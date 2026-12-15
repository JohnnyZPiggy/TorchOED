"""Monotone multiplicative and Burg mirror-descent approximate-design updates (P5 gates §174, §190, §220)."""
import torch

from ..certificates.finite import _mixed_precision_certificate
from ..certificates.screening import screen_d, screen_kiefer
from ..criteria import a_optimality, d_optimality, i_optimality
from ..operators.information import _gram_float32, _sensitivities_f32_a


def _multiplicative_weights(F, initial_weights):
    m = F.shape[0]
    if initial_weights is None:
        w = F.new_full((m,), 1 / m)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (m,)
                or not bool(torch.isfinite(initial_weights).all())
                or bool((initial_weights < 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be finite nonnegative float64 (m,) summing to 1")
        w = initial_weights.clone()
    return w


def _multiplicative_float32(F, tol, max_iter, initial_weights):
    w = _multiplicative_weights(F, initial_weights)
    p = F.shape[1]
    best, stale, used = 0., 0, 0
    for _ in range(max_iter):
        gram, coefficient = _gram_float32(F, w, chunk=4096)
        certificate = _mixed_precision_certificate(F, gram, coefficient)
        bound = certificate["d_efficiency_bound"]
        eta = certificate["eta_bar"]
        if not eta < 1 or bound >= 1 - max(tol, 10 * eta):
            break
        if bound >= best + 1e-12:
            best, stale = bound, 0
        else:
            stale += 1
            if stale == 20:
                break
        L = torch.linalg.cholesky(gram)
        W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
        w = w * W.square().sum(1) / p
        w = w / w.sum()
        used += 1
    return w, used


def _multiplicative_float32_a(F, tol, max_iter, initial_weights):
    w = _multiplicative_weights(F, initial_weights)
    best, stale, used = 0.0, 0, 0
    for _ in range(max_iter):
        gram, _ = _gram_float32(F, w, chunk=4096)
        sens = _sensitivities_f32_a(F, gram)
        bound = sens["efficiency_lower"]
        if not (sens["coefficient"] < float("inf")) or bound >= 1.0 - max(tol, 1e-5):
            break
        if bound >= best + 1e-12:
            best, stale = bound, 0
        else:
            stale += 1
            if stale == 20:
                break
        v = w * sens["a"].clamp_min(0).sqrt()
        w = v / v.sum()
        used += 1
    return w, used

def _multiplicative_design(F, criterion, B, tol, max_iter, initial_weights, screen_every=0):
    m, p = F.shape
    if criterion == "I":
        if (B is None or B.dtype != F.dtype or B.device != F.device
                or B.shape != (p, p) or not torch.allclose(B, B.mT)):
            raise ValueError("I requires symmetric float64 B matching F")
    elif B is not None:
        raise ValueError("B is only used for I")
    w = _multiplicative_weights(F, initial_weights)
    eye = torch.eye(p, dtype=F.dtype, device=F.device) if criterion == "A" else None
    if screen_every > 0:
        active = torch.arange(m, device=F.device)
        F_act, screen_gap, next_screen = F, screen_every, screen_every
        for k in range(max_iter + 1):
            M = F_act.mT @ (w[:, None] * F_act)
            L = torch.linalg.cholesky(M)
            W = torch.linalg.solve_triangular(L.mT, F_act, upper=True, left=False)
            if criterion == "D":
                s, tau = W.square().sum(1), F.new_tensor(p)
            else:
                V = torch.linalg.solve_triangular(L, eye, upper=False)
                s, tau = (W @ V).square().sum(1), V.square().sum()
            beta = float(tau / s.max())
            if beta >= 1 - tol or k == max_iter:
                w_full = F.new_zeros(m)
                w_full[active] = w
                W_full = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
                if criterion == "D":
                    eff_full = float(p / W_full.square().sum(1).max())
                    val = d_optimality(M)
                else:
                    V_full = torch.linalg.solve_triangular(L, eye, upper=False)
                    eff_full = float(V_full.square().sum() / (W_full @ V_full).square().sum(1).max())
                    val = a_optimality(M)
                return dict(weights=w_full, value=val, efficiency_bound=eff_full, iterations=k)
            if criterion == "D":
                w = w * s / p
            else:
                v = w * s.sqrt()
                w = v / v.sum()
            if k + 1 == next_screen:
                mask = screen_d(F_act, w) if criterion == "D" else screen_kiefer(F_act, w, q=-1.0)
                if bool(mask.any()):
                    keep = ~mask
                    active = active[keep]
                    F_act = F_act[keep]
                    w = w[keep]
                    w = w / w.sum()
                    screen_gap = screen_every
                else:
                    screen_gap *= 2
                next_screen = (k + 1) + screen_gap
    for k in range(max_iter + 1):
        M = F.mT @ (w[:, None] * F)
        L = torch.linalg.cholesky(M)
        W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
        d = W.square().sum(1)
        if criterion == "D":
            s, tau = d, F.new_tensor(p)
        elif criterion == "A":
            V = torch.linalg.solve_triangular(L, eye, upper=False)
            s, tau = (W @ V).square().sum(1), V.square().sum()
        else:
            H = torch.cholesky_inverse(L)
            R = F @ H
            s, tau = (R * (R @ B)).sum(1).clamp_min(0), (B * H).sum()
        beta = float(tau / s.max())
        if beta >= 1 - tol or k == max_iter:
            value = (d_optimality(M) if criterion == "D" else
                     a_optimality(M) if criterion == "A" else i_optimality(M, B))
            return dict(weights=w, value=value, efficiency_bound=beta, iterations=k)
        if criterion == "D":
            w = w * d / p
        elif criterion == "A":
            v = w * s.sqrt()
            w = v / v.sum()
        else:
            v = w * s.sqrt()
            w = (w + v / v.sum()) / 2


def _burg_step(w: torch.Tensor, g: torch.Tensor, L_lip: float) -> torch.Tensor:
    d = 1.0 / w + g / L_lip
    u = d - d.min()
    buf = torch.empty_like(u)
    mu = 1.0
    for _ in range(60):
        torch.add(u, mu, out=buf).reciprocal_()
        total = float(buf.sum().item())
        if abs(total - 1.0) <= 1e-14:
            return buf.div_(total)
        mu += (total - 1.0) / float(torch.dot(buf, buf).item())
    torch.add(u, mu, out=buf).reciprocal_()
    return buf.div_(buf.sum())


def _mirror_design(F, criterion, tol, max_iter, initial_weights, screen_every=0):
    m, p = F.shape
    if initial_weights is None:
        w = F.new_full((m,), 1.0 / m)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (m,)
                or not bool(torch.isfinite(initial_weights).all())
                or bool((initial_weights <= 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be strictly positive float64 (m,) summing to 1")
        w = initial_weights.clone()
    eye = torch.eye(p, dtype=F.dtype, device=F.device) if criterion == "A" else None
    L_lip = 1.0 if criterion == "D" else None
    M = F.mT @ (w[:, None] * F)
    L_chol = torch.linalg.cholesky(M)
    V = torch.linalg.solve_triangular(L_chol, eye, upper=False) if criterion == "A" else None
    tau = F.new_tensor(p) if criterion == "D" else V.square().sum()
    active = torch.arange(m, device=F.device) if screen_every else None
    F_act = F
    next_screen = screen_gap = screen_every
    for k in range(max_iter + 1):
        W = torch.linalg.solve_triangular(L_chol.mT, F_act, upper=True, left=False)
        s = W.square().sum(1) if criterion == "D" else (W @ V).square().sum(1)
        beta = float(tau / s.max())
        if beta >= 1 - tol or k == max_iter:
            value = d_optimality(M) if criterion == "D" else a_optimality(M)
            if active is not None:
                w_full = F.new_zeros(m)
                w_full[active] = w
                w = w_full
                W_full = torch.linalg.solve_triangular(L_chol.mT, F, upper=True, left=False)
                s_full = W_full.square().sum(1) if criterion == "D" else (W_full @ V).square().sum(1)
                beta = float(tau / s_full.max())
            return dict(weights=w, value=value, efficiency_bound=beta, iterations=k)
        g = -s
        if criterion == "D":
            w = _burg_step(w, g, 1.0)
            M = F_act.mT @ (w[:, None] * F_act)
            L_chol = torch.linalg.cholesky(M)
        else:
            phi_w = float(tau)
            L_hat = max(float(s.max()), 4 * phi_w)
            if L_lip is None:
                L_lip = 2.0 * phi_w
                L_min = 2**-40 * L_lip
            else:
                L_lip = min(L_hat, max(L_min, L_lip / 2))
            while True:
                v = _burg_step(w, g, L_lip)
                M_v = F_act.mT @ (v[:, None] * F_act)
                L_v, info = torch.linalg.cholesky_ex(M_v)
                if int(info.item()) == 0:
                    V_v = torch.linalg.solve_triangular(L_v, eye, upper=False)
                    tau_v = V_v.square().sum()
                    if L_lip < L_hat:
                        ratio = v / w
                        dh = float((ratio - torch.log(ratio) - 1.0).sum().item())
                    if L_lip >= L_hat or float(tau_v) <= phi_w + float((g * (v - w)).sum().item()) + L_lip * dh:
                        w, M, L_chol, V, tau = v, M_v, L_v, V_v, tau_v
                        break
                if L_lip >= L_hat:
                    raise RuntimeError("A-mirror step at the proven cap lost positive definiteness")
                L_lip = min(2 * L_lip, L_hat)
        if active is not None and k + 1 == next_screen:
            mask = screen_d(F_act, w) if criterion == "D" else screen_kiefer(F_act, w, q=-1.0)
            if bool(mask.any()):
                keep = ~mask
                active, F_act, w = active[keep], F_act[keep], w[keep]
                w = w / w.sum()
                M = F_act.mT @ (w[:, None] * F_act)
                L_chol = torch.linalg.cholesky(M)
                if criterion == "A":
                    V = torch.linalg.solve_triangular(L_chol, eye, upper=False)
                    tau = V.square().sum()
                screen_gap = screen_every
            else:
                screen_gap *= 2
            next_screen = k + 1 + screen_gap

