"""Finite-scenario maximin design solvers and certificates (P3 gate §161–§165, §180–§181)."""
from collections.abc import Callable
import torch

from ..certificates.robust import (
    _maximin_evaluate,
    box_a_bound,
    box_affine_bound,
    box_hessian_bounds,
    box_lower_bound,
)
from ..criteria import a_optimality, d_optimality, i_optimality
from ..information import weighted_information
from ..certificates.rounding import efficient_rounding
from .approximate import approximate_design


def maximin_certificate(F: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *,
                        B: torch.Tensor | None = None, lam: torch.Tensor | None = None,
                        tol: float = 1e-9, max_iter: int = 100_000) -> dict[str, torch.Tensor | float]:
    """Evaluate §161–§162 finite-scenario enclosures, not a maximin optimizer.

    Local approximate_design solves supply certified normalizer enclosures;
    no continuous-parameter or true-prior guarantee is made.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or F.shape[0] < 1 or criterion not in ("D", "A", "I")
            or weights.shape != F.shape[1:2]):
        raise ValueError("F must be float64 (K,m,p), weights (m,), criterion D/A/I")
    K, _, p = F.shape
    if criterion == "I" and (B is None or B.shape != (K, p, p)):
        raise ValueError("I requires matched B(K,p,p)")
    if lam is None:
        lam = F.new_full((K,), 1/K)
    if (lam.shape != (K,) or lam.dtype != F.dtype or lam.device != F.device
            or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any())
            or abs(float(lam.sum())-1) > 1e-12):
        raise ValueError("lam must be a matching probability vector (K,)")
    local, bounds = _maximin_locals(F, criterion, B, tol, max_iter)
    return _maximin_evaluate(F, weights, criterion, B, lam, local, bounds)[1]


def maximin_rounding(F: torch.Tensor, weights: torch.Tensor, n: int, criterion: str = "D", *,
                     B: torch.Tensor | None = None, lam: torch.Tensor | None = None,
                     tol: float = 1e-9, max_iter: int = 100_000) -> dict[str, torch.Tensor | float]:
    """Round common weights with the finite-scenario bound of P3_GATE section 165.

    Bounds concern the approximate and best n-run optima, not float64 intervals.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or F.shape[0] < 1 or criterion not in ("D", "A", "I")
            or weights.shape != F.shape[1:2]):
        raise ValueError("F must be float64 (K,m,p), weights (m,), criterion D/A/I")
    K, _, p = F.shape
    if criterion == "I" and (B is None or B.shape != (K, p, p)):
        raise ValueError("I requires matched B(K,p,p)")
    if lam is None:
        lam = F.new_full((K,), 1/K)
    if (lam.shape != (K,) or lam.dtype != F.dtype or lam.device != F.device
            or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any())
            or abs(float(lam.sum())-1) > 1e-12):
        raise ValueError("lam must be a matching probability vector (K,)")
    rounded = efficient_rounding(weights, n)
    x = rounded['counts'].to(dtype=F.dtype) / n
    local, bounds = _maximin_locals(F, criterion, B, tol, max_iter)
    before = _maximin_evaluate(F, weights, criterion, B, lam, local, bounds)[1]
    after = _maximin_evaluate(F, x, criterion, B, lam, local, bounds)[1]
    v, vx = before['scenario_values'], after['scenario_values']
    r = float(((vx-v).min()/p).exp() if criterion == "D" else (v/vx).min())
    return dict(counts=rounded['counts'], ids=rounded['ids'], epsilon=rounded['epsilon'], r=r,
                ratio_bound_weights=before['ratio_bound'], ratio_bound_direct=after['ratio_bound'],
                ratio_bound=max(after['ratio_bound'], min(1., r*before['ratio_bound'])),
                worst_efficiency_lower=after['worst_efficiency_lower'])


def _maximin_locals(F, criterion, B, tol, max_iter):
    local, bounds = [], []
    for j, X in enumerate(F):
        result = approximate_design(X, criterion, B=B[j] if criterion == "I" else None,
                                    tol=tol, max_iter=max_iter)
        Q = weighted_information(X, result['weights'])
        local.append(d_optimality(Q) if criterion == "D" else
                     -a_optimality(Q) if criterion == "A" else -i_optimality(Q, B[j]))
        bounds.append(result['efficiency_bound'])
    return torch.stack(local), F.new_tensor(bounds)


def _maximin_mirror_prox(F, local, bounds, tol, max_iter, delta):
    K, m, p = F.shape
    u = F.new_full((m,), 1 / m)
    log_v, log_l = u.log(), F.new_full((K,), 1 / K).log()
    v, lam = log_v.exp(), log_l.exp()

    def op(v_, l_):
        w_ = delta * u + (1 - delta) * v_
        L = torch.linalg.cholesky(weighted_information(F, w_.expand(K, -1)))
        l_val = (2 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - local) / p
        Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
        d = (Z * Z).sum(-2) / p
        return -(1 - delta) * (l_ @ d), l_val

    def prox(lv, ll, eta, fv, fl):
        nv, nl = lv - eta * fv, ll - eta * fl
        return nv - torch.logsumexp(nv, 0), nl - torch.logsumexp(nl, 0)

    if max_iter == 0:
        cert = _maximin_evaluate(F, u, "D", None, lam, local, bounds)[1]
        reason = "certified" if cert['ratio_bound'] >= 1 - tol else "max_iter"
        return dict(weights=u.clone(), lam=lam.clone(),
                    worst_efficiency_lower=cert['worst_efficiency_lower'],
                    ratio_bound=cert['ratio_bound'], iterations=0,
                    temperature=0.0, reason=reason)
    fv, fl = op(v, lam)
    S_v, S_l, eta_prev = torch.zeros_like(v), torch.zeros_like(lam), 1.0
    for iteration in range(1, max_iter + 1):
        eta = min(1.0, 2.0 * eta_prev)
        while True:
            yv_log, yl_log = prox(log_v, log_l, eta, fv, fl)
            yv, yl = yv_log.exp(), yl_log.exp()
            fyv, fyl = op(yv, yl)
            dz = (float((yv - v).abs().sum()) ** 2 + float((yl - lam).abs().sum()) ** 2) ** 0.5
            df = (float((fyv - fv).abs().max()) ** 2 + float((fyl - fl).abs().max()) ** 2) ** 0.5
            if eta * df <= dz + 1e-13 * eta:
                break
            eta *= 0.5
        log_v, log_l = prox(log_v, log_l, eta, fyv, fyl)
        v, lam = log_v.exp(), log_l.exp()
        S_v, S_l, eta_prev = S_v + eta * yv, S_l + eta * yl, eta
        w_last = delta * u + (1 - delta) * v
        c_last = _maximin_evaluate(F, w_last, "D", None, lam, local, bounds)[1]
        # Renormalize averaged blocks: equals S_y / S_eta in exact arithmetic, removes float64 drift.
        v_avg, l_avg = S_v / S_v.sum(), S_l / S_l.sum()
        w_avg = delta * u + (1 - delta) * v_avg
        c_avg = _maximin_evaluate(F, w_avg, "D", None, l_avg, local, bounds)[1]
        if c_last['ratio_bound'] >= c_avg['ratio_bound']:
            w_out, l_out, cert = w_last, lam, c_last
        else:
            w_out, l_out, cert = w_avg, l_avg, c_avg
        if cert['ratio_bound'] >= 1 - tol or iteration == max_iter:
            reason = "certified" if cert['ratio_bound'] >= 1 - tol else "max_iter"
            return dict(weights=w_out.clone(), lam=l_out.clone(),
                        worst_efficiency_lower=cert['worst_efficiency_lower'],
                        ratio_bound=cert['ratio_bound'], iterations=iteration,
                        temperature=0.0, reason=reason)
        fv, fl = op(v, lam)


def maximin_design(F: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None,
                   tol: float = 1e-6, max_iter: int = 10_000,
                   initial_weights: torch.Tensor | None = None, local_tol: float = 1e-9,
                   local_max_iter: int = 100_000, method: str = "frank_wolfe",
                   delta: float = 0.5) -> dict[str, torch.Tensor | float | int | str]:
    """Optimize finite-scenario common weights by §163–§164 smoothed away-step Frank–Wolfe.

    Returns the original enclosed certificate, not a continuum or true-prior bound.
    Caps and numerical stops do not imply convergence or a rate.
    `lam` reproduces the returned certificate via `maximin_certificate(F, weights, criterion, lam=lam)`.
    method="mirror_prox" is the §180–§181 restricted adaptive entropic mirror-prox (D only);
    its weights are ≥ δ/m on every candidate, so it suits small, interior problems;
    the returned certificate is the §161 enclosure at the returned design.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or F.shape[0] < 1 or criterion not in ("D", "A", "I")):
        raise ValueError("F must be float64 (K,m,p), criterion D/A/I")
    if not 0 <= tol < 1 or type(max_iter) is not int or max_iter < 0:
        raise ValueError("require 0 <= tol < 1 and nonnegative integer max_iter")
    if method not in ("frank_wolfe", "mirror_prox"):
        raise ValueError("method must be 'frank_wolfe' or 'mirror_prox'")
    if method == "mirror_prox":
        if criterion != "D" or initial_weights is not None or not (0 < delta < 1):
            raise ValueError("mirror_prox requires criterion='D', initial_weights=None, 0 < delta < 1")
        local, bounds = _maximin_locals(F, criterion, B, local_tol, local_max_iter)
        return _maximin_mirror_prox(F, local, bounds, tol, max_iter, delta)
    K, m, p = F.shape
    if criterion == "I" and (B is None or B.shape != (K, p, p)):
        raise ValueError("I requires matched B(K,p,p)")
    w = F.new_full((m,), 1/m) if initial_weights is None else initial_weights.clone()
    if (w.shape != (m,) or w.dtype != F.dtype or w.device != F.device
            or not bool(torch.isfinite(w).all()) or bool((w < 0).any())
            or abs(float(w.sum())-1) > 1e-12):
        raise ValueError("initial_weights must be a matching probability vector")
    local, bounds = _maximin_locals(F, criterion, B, local_tol, local_max_iter)
    t, iteration, reason = 1., 0, None
    def objective(M):
        L = torch.linalg.cholesky(M)
        value = 2*L.diagonal(dim1=-2, dim2=-1).log().sum(-1) if criterion == "D" else (
            -torch.cholesky_inverse(L).diagonal(dim1=-2, dim2=-1).sum(-1)
            if criterion == "A" else -(B*torch.cholesky_inverse(L)).sum((-2, -1)))
        return (value-local)/p if criterion == "D" else value/local
    while True:
        M = weighted_information(F, w.expand(K, -1))
        z = objective(M)
        logsum = torch.logsumexp(-z/t, 0)
        lam = torch.softmax(-z/t, 0)
        sensitivity, certificate = _maximin_evaluate(F, w, criterion, B, lam, local, bounds)
        if reason is None:
            reason = "certified" if certificate['ratio_bound'] >= 1-tol else (
                "max_iter" if iteration == max_iter else None)
        if reason is not None:
            return dict(weights=w.clone(), lam=lam.clone(),
                        worst_efficiency_lower=certificate['worst_efficiency_lower'],
                        ratio_bound=certificate['ratio_bound'], iterations=iteration,
                        temperature=t, reason=reason)
        g = (lam[:, None]*sensitivity/(p if criterion == "D" else local[:, None])).sum(0)
        G = g.max()-w@g
        if G <= t:
            t /= 2
            if t < 1e-300:
                reason = "temperature"
            continue
        u = (g >= g.max()-1e-12*g.max().abs()).to(F.dtype)
        u /= u.sum()
        U = weighted_information(F, u.expand(K, -1))
        active = w > 0
        gmin = g[active].min()
        v = (active & (g <= gmin+1e-12*gmin.abs())).to(F.dtype)
        v /= v.sum()
        A = w@g-v@g
        fw = bool(G >= A)
        if fw:
            V, d, alpha_max, slope, drop = M, u-w, w.new_tensor(1.), G, active
        else:
            V = weighted_information(F, v.expand(K, -1))
            d = w-v
            neg = d < 0
            alpha_max = (-w[neg]/d[neg]).min()
            slope, drop = A, neg & (-w/d == alpha_max)
        for halving in range(61):
            alpha = alpha_max*2.**(-halving)
            trial = (1-alpha)*M+alpha*U if fw else M+alpha*(M-V)
            if bool((torch.linalg.cholesky_ex(trial).info == 0).all()) and (
                    -t*torch.logsumexp(-objective(trial)/t, 0) >= -t*logsum+alpha*slope/4):
                w = (1-alpha)*w+alpha*u if fw else w+alpha*d
                if not fw:
                    if alpha == alpha_max:
                        w[drop] = 0.
                    w.clamp_(min=0)
                w /= w.sum()
                iteration += 1
                break
        else:
            reason = "line_search"


def box_maximin_design(
    features: Callable[[torch.Tensor], torch.Tensor],
    hessian_bounds: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    criterion: str = "D",
    eps: float = 0.1,
    tol: float = 1e-6,
    max_boxes: int = 4096,
    max_rounds: int = 50,
    whiten: bool = False,
    metric_hessian_bounds: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor | float | int | str]:
    """Branch-and-bound maximin D- or A-optimal design over a parameter box (P9 gate §195 (b), §197 (d), §204, §215).

    Certifies tau* in [lower, upper] in standardized log-efficiency units:
    ``(log det M - phi) / p`` for D, ``log(Phi* / Phi)`` for A.
    Float64 bounds, not interval certificates; worst-case O(eps^-d) boxes (§197 (e)).
    """
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    if criterion == "A" and (whiten or metric_hessian_bounds is not None):
        raise ValueError("whiten and metric_hessian_bounds are not supported for criterion='A'")
    if metric_hessian_bounds is not None and not whiten:
        raise ValueError("metric_hessian_bounds requires whiten=True")
    if (not isinstance(lower, torch.Tensor) or not isinstance(upper, torch.Tensor)
            or lower.ndim != 1 or lower.shape[0] < 1 or upper.shape != lower.shape
            or lower.dtype != torch.float64 or upper.dtype != torch.float64
            or lower.device != upper.device or not bool(torch.isfinite(lower).all())
            or not bool(torch.isfinite(upper).all()) or bool((lower > upper).any())):
        raise ValueError("lower and upper must be finite float64 (d,) tensors with lower <= upper")
    def _fin(x: float) -> bool:
        return x == x and abs(x) != float("inf")

    if (isinstance(eps, bool) or not isinstance(eps, (int, float)) or not _fin(float(eps)) or eps <= 0.0
            or isinstance(tol, bool) or not isinstance(tol, (int, float)) or not _fin(float(tol)) or not (0.0 <= tol < 1.0)
            or type(max_boxes) is not int or max_boxes < 1
            or type(max_rounds) is not int or max_rounds < 1):
        raise ValueError("require finite eps > 0, 0 <= tol < 1, and int max_boxes, max_rounds >= 1")
    from ..approximate import approximate_design, maximin_design

    jac_fn = torch.func.jacrev(features)
    m_ref: int | None = None
    p_ref: int | None = None

    def make_box(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal m_ref, p_ref
        c, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
        Fc = features(c)
        if Fc.ndim != 2 or Fc.dtype != torch.float64 or Fc.device != lo.device:
            raise ValueError("features(theta) must return float64 (m, p) on lower's device")
        if m_ref is None:
            m_ref, p_ref = int(Fc.shape[0]), int(Fc.shape[1])
        elif Fc.shape != (m_ref, p_ref):
            raise ValueError("features(theta) shape mismatch across boxes")
        J0 = jac_fn(c)
        Hb = hessian_bounds(lo, hi)
        if Hb.shape != (m_ref,):
            raise ValueError("hessian_bounds(lo, hi) must return shape (m,)")
        v = approximate_design(Fc, criterion, tol=1e-12)["weights"]
        assert isinstance(v, torch.Tensor)
        ref = Fc.T @ (v[:, None] * Fc) if criterion == "D" else v
        return (lo, hi, hw, Fc, J0, Hb, ref)

    boxes = [make_box(lower.clone(), upper.clone())]
    best_lower, best_upper = float("-inf"), float("inf")
    best_w: torch.Tensor | None = None
    for rnd in range(1, max_rounds + 1):
        F_stack = torch.stack([b[3] for b in boxes], dim=0)
        res = maximin_design(F_stack, criterion, tol=tol)
        w_t = res["weights"]
        assert isinstance(w_t, torch.Tensor)
        f_t = torch.tensor(float(res["worst_efficiency_lower"]), dtype=torch.float64).log().item()
        U_t = f_t - torch.tensor(float(res["ratio_bound"]), dtype=torch.float64).log().item()
        if criterion == "D":
            L_vals = [
                box_affine_bound(
                    b[3], b[4], b[5], w_t, b[2], M0=b[6], whiten=whiten,
                    hessian_metric=(None if metric_hessian_bounds is None else (lambda C, lo=b[0], hi=b[1]: metric_hessian_bounds(lo, hi, C))),
                )["lower"]
                for b in boxes
            ]
        else:
            L_vals = [
                box_a_bound(b[3], b[4], b[5], w_t, b[2], reference_weights=b[6])["l_a"]
                for b in boxes
            ]
        lower_t = min(L_vals)
        if best_w is None or lower_t > best_lower:
            best_lower, best_w = lower_t, w_t
        if U_t < best_upper:
            best_upper = U_t
        thresh = f_t - eps if criterion == "D" else best_upper - eps
        marked = [i for i, lb in enumerate(L_vals) if lb < thresh]
        if not marked:
            return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
                    "boxes": len(boxes), "rounds": rnd, "reason": "certified"}
        if rnd == max_rounds:
            return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
                    "boxes": len(boxes), "rounds": rnd, "reason": "max_rounds"}
        if len(boxes) + len(marked) > max_boxes:
            return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
                    "boxes": len(boxes), "rounds": rnd, "reason": "max_boxes"}
        marked_set = set(marked)
        next_boxes = []
        for idx, b in enumerate(boxes):
            if idx not in marked_set:
                next_boxes.append(b)
            else:
                lo, hi = b[0], b[1]
                dim = int((hi - lo).argmax().item())
                mid = 0.5 * (lo[dim] + hi[dim])
                hi_l, lo_r = hi.clone(), lo.clone()
                hi_l[dim], lo_r[dim] = mid, mid
                next_boxes.append(make_box(lo, hi_l))
                next_boxes.append(make_box(lo_r, hi))
        boxes = next_boxes
    assert best_w is not None
    return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
            "boxes": len(boxes), "rounds": max_rounds, "reason": "max_rounds"}
