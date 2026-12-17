"""Entropic mirror-prox for finite-scenario maximin designs (§180–§181)."""
import torch

from ..certificates.robust import _maximin_evaluate
from ..information import weighted_information


def _maximin_mirror_prox(F, local, bounds, tol, max_iter, delta):
    K, m, p = F.shape
    u = F.new_full((m,), 1 / m)
    log_v, log_l = u.log(), F.new_full((K,), 1 / K).log()
    v, lam = log_v.exp(), log_l.exp()

    def op(v_, l_):
        w_ = delta * u + (1 - delta) * v_
        L = torch.linalg.cholesky(weighted_information(F, w_.expand(K, -1), max_elements=max(1_000_000, F.numel())))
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
