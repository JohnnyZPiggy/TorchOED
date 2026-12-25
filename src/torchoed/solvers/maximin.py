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
from .interior_point import _interior_maximin, _maximin_active_set
from .mirror_prox import _maximin_mirror_prox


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


_ACTIVE_I_MIN_M = 2_000


def _maximin_locals(F, criterion, B, tol, max_iter, *, return_support: bool = False):
    local, bounds, supp = [], [], []
    w_prev = None
    cpu_a = criterion == "A" and F.device.type != "cpu"
    warm = criterion in ("D", "A") and F.shape[1] > 2_000 and (F.device.type == "cpu" or cpu_a)
    for j in range(F.shape[0]):
        X = F[j].to("cpu") if cpu_a else F[j]
        result = None
        if criterion == "I" and w_prev is not None and X.shape[0] > _ACTIVE_I_MIN_M:
            S0 = torch.nonzero(w_prev > 0).flatten()
            M0 = weighted_information(X[S0], w_prev[S0])
            Z = X @ torch.cholesky_inverse(torch.linalg.cholesky(M0))
            d = ((Z @ B[j]) * Z).sum(1)
            d[S0] = float("-inf")
            k_seed = min(max(3 * S0.numel(), 256), X.shape[0] - S0.numel())
            S = torch.cat([S0, torch.topk(d, k_seed).indices]) if k_seed > 0 else S0
            for _ in range(4):
                r = approximate_design(X[S], "I", B=B[j], tol=tol, max_iter=max_iter)
                w = X.new_zeros(X.shape[0]).index_copy_(0, S, r["weights"])
                full = approximate_design(X, "I", B=B[j], tol=tol, max_iter=0, initial_weights=w)
                if full["efficiency_bound"] >= 1.0 - tol:
                    result = full
                    break
                M = weighted_information(X[S], r["weights"])
                Z = X @ torch.cholesky_inverse(torch.linalg.cholesky(M))
                d = ((Z @ B[j]) * Z).sum(1)
                d[S] = float("-inf")
                k_add = min(max(3 * S.numel(), 256), X.shape[0] - S.numel())
                if k_add == 0:
                    break
                S = torch.cat([S, torch.topk(d, k_add).indices])
        if result is None:
            result = approximate_design(X, criterion, B=B[j] if criterion == "I" else None,
                                        tol=tol, max_iter=max_iter, initial_weights=w_prev if warm else None)
        Q = weighted_information(X, result['weights'], max_elements=max(1_000_000, X.numel()))
        local.append(d_optimality(Q) if criterion == "D" else
                     -a_optimality(Q) if criterion == "A" else -i_optimality(Q, B[j]))
        if criterion in ("D", "A") and result['efficiency_bound'] < 1.0 - tol:
            S = torch.nonzero(result['weights'] > 0).flatten()

            def _eval(wn, ln, it, X=X, S=S):
                r = approximate_design(X, criterion, tol=tol, max_iter=0,
                                       initial_weights=X.new_zeros(X.shape[0]).index_copy_(0, S, wn))
                return r['efficiency_bound'], r['efficiency_bound'] >= 1.0 - tol, r
            polish = _maximin_interior(X[S][None], criterion, None, local[-1][None], X.new_ones(1), tol, max_iter, evaluate=_eval)
            if polish['efficiency_bound'] > result['efficiency_bound']:
                result = polish
                Q = weighted_information(X, result['weights'], max_elements=max(1_000_000, X.numel()))
                local[-1] = d_optimality(Q) if criterion == "D" else -a_optimality(Q)
        w_prev = result['weights']
        bounds.append(result['efficiency_bound'])
        if return_support:
            supp.append(torch.nonzero(result['weights'] > 1e-9).flatten())
    out = (torch.stack(local).to(F.device), F.new_tensor(bounds))
    return (*out, torch.cat(supp).unique().to(F.device) if supp else F.new_empty((0,), dtype=torch.long)) if return_support else out


def _maximin_interior(F, criterion, B, local, bounds, tol, max_iter, evaluate=None, w0=None, lam0=None):
    K, m, p = F.shape
    iu = torch.triu_indices(p, p, device=F.device)
    c = torch.where(iu[0] == iu[1], 1.0, 2.0 ** 0.5).to(dtype=F.dtype)

    def _oracle(w_cur: torch.Tensor, lam_cur: torch.Tensor):
        L, info = torch.linalg.cholesky_ex(weighted_information(F, w_cur.expand(K, -1), max_elements=max(1_000_000, F.numel())))
        if bool((info != 0).any()):
            return None
        if criterion == "D":
            v = (2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - local) / p
            Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
            g = Z.square().sum(1) / p
            V = Z[:, iu[0]] * Z[:, iu[1]] * c[None, :, None]
            B_mat = (V * (lam_cur / p).sqrt()[:, None, None]).reshape(-1, m)
            return v, g, B_mat.mT @ B_mat
        v, g, H = F.new_empty((K,)), F.new_empty((K, m)), F.new_zeros((m, m))
        for k in range(K):
            inv = torch.cholesky_inverse(L[k])
            Rk = F[k] @ inv
            RCk = Rk if criterion == "A" else Rk @ B[k]
            ak = local[k]
            v[k] = (-inv.diagonal().sum() if criterion == "A" else -(B[k] * inv).sum()) / ak
            g[k] = (Rk * RCk).sum(1) / ak
            H.add_((Rk @ F[k].T) * (RCk @ Rk.T), alpha=float(2.0 * lam_cur[k] / ak))
        return v, g, H

    def _eval(wn: torch.Tensor, ln: torch.Tensor, it: int):
        cert = _maximin_evaluate(F, wn, criterion, B, ln, local, bounds)[1]
        payload = dict(weights=wn.clone(), lam=ln.clone(), worst_efficiency_lower=cert["worst_efficiency_lower"],
                       ratio_bound=cert["ratio_bound"], iterations=it, temperature=0.0, reason="max_iter")
        return cert["ratio_bound"], cert["ratio_bound"] >= 1.0 - tol, payload

    best, iters, reason = _interior_maximin(K, m, dtype=F.dtype, device=F.device, oracle=_oracle,
                                            evaluate=_eval if evaluate is None else evaluate, max_iter=max_iter,
                                            w0=w0, lam0=lam0)
    return best if evaluate is not None else {**best, "iterations": iters, "reason": reason}


def maximin_design(F: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None,
                   tol: float = 1e-6, max_iter: int = 10_000,
                   initial_weights: torch.Tensor | None = None, local_tol: float = 1e-9,
                   local_max_iter: int = 100_000, method: str = "frank_wolfe",
                   delta: float = 0.5, scan: str = "float64", screen: bool = False) -> dict[str, torch.Tensor | float | int | str]:
    """Optimize finite-scenario common weights by §163–§164 smoothed away-step Frank–Wolfe.

    Returns the original enclosed certificate, not a continuum or true-prior bound.
    Caps and numerical stops do not imply convergence or a rate.
    `lam` reproduces the returned certificate via `maximin_certificate(F, weights, criterion, lam=lam)`.
    method="mirror_prox" is the §180–§181 restricted adaptive entropic mirror-prox (D only);
    its weights are ≥ δ/m on every candidate, so it suits small, interior problems;
    method="interior" runs a primal-dual interior-point search (D, A, or I); for m > 2 000 it
    uses an active set and evaluates the §161–§162 certificate on all m candidates;
    the returned certificate is always the §161–§162 enclosure at the returned design.
    D/A local optima that stop short of 1 − local_tol are polished by an interior-point solve on their support, certified on all candidates.
    On CUDA the active-set sub-solves run on the CPU (small dense problems).
    scan='float32' screens the full-set certificate scan in float32 with the §253/§276 certified intervals and re-evaluates the remaining candidates in float64; the certificate is the float64 one.
    screen=True uses §299 (D), §302 (A) or §323 (I) safe screening after each active-set round; the certificate then refers to the remaining candidates and bounds the full-problem optimum (§299 (d), §302 (d), §323 (b)).
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or F.shape[0] < 1 or criterion not in ("D", "A", "I")):
        raise ValueError("F must be float64 (K,m,p), criterion D/A/I")
    if not 0 <= tol < 1 or type(max_iter) is not int or max_iter < 0:
        raise ValueError("require 0 <= tol < 1 and nonnegative integer max_iter")
    if method not in ("frank_wolfe", "mirror_prox", "interior"):
        raise ValueError("method must be 'frank_wolfe', 'mirror_prox', or 'interior'")
    if scan not in ("float64", "float32"):
        raise ValueError("scan must be 'float64' or 'float32'")
    if scan == "float32" and (method != "interior" or criterion not in ("D", "A")):
        raise ValueError("scan='float32' requires method='interior' and criterion 'D' or 'A'")
    if screen and (method != "interior" or criterion not in ("D", "A", "I") or scan != "float64"):
        raise ValueError("screen=True requires method='interior', criterion 'D', 'A' or 'I', and scan='float64'")
    K, m, p = F.shape
    if criterion == "I" and (B is None or B.shape != (K, p, p)):
        raise ValueError("I requires matched B(K,p,p)")
    if method == "mirror_prox":
        if criterion != "D" or initial_weights is not None or not (0 < delta < 1):
            raise ValueError("mirror_prox requires criterion='D', initial_weights=None, 0 < delta < 1")
        local, bounds = _maximin_locals(F, criterion, B, local_tol, local_max_iter)
        return _maximin_mirror_prox(F, local, bounds, tol, max_iter, delta)
    if method == "interior":
        if initial_weights is not None:
            raise ValueError("interior requires initial_weights=None")
        if m > 2_000:
            local, bounds, supp = _maximin_locals(F, criterion, B, local_tol, local_max_iter, return_support=True)
            def _solve_sub(Fs, sub_tol, w0=None, lam0=None):
                if Fs.device.type == "cpu":
                    return _maximin_interior(Fs, criterion, B, local, bounds, sub_tol, max_iter, w0=w0, lam0=lam0)
                res = _maximin_interior(
                    Fs.to("cpu"), criterion, None if B is None else B.to("cpu"),
                    local.to("cpu"), bounds.to("cpu"), sub_tol, max_iter,
                    w0=None if w0 is None else w0.to("cpu"),
                    lam0=None if lam0 is None else lam0.to("cpu"),
                )
                return {k: v.to(Fs.device) if isinstance(v, torch.Tensor) else v for k, v in res.items()}
            return _maximin_active_set(F, criterion, B, local, bounds, supp, _solve_sub, tol, scan=scan, screen=screen)
        local, bounds = _maximin_locals(F, criterion, B, local_tol, local_max_iter)
        return _maximin_interior(F, criterion, B, local, bounds, tol, max_iter)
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
        M = weighted_information(F, w.expand(K, -1), max_elements=max(1_000_000, F.numel()))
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
        U = weighted_information(F, u.expand(K, -1), max_elements=max(1_000_000, F.numel()))
        active = w > 0
        gmin = g[active].min()
        v = (active & (g <= gmin+1e-12*gmin.abs())).to(F.dtype)
        v /= v.sum()
        A = w@g-v@g
        fw = bool(G >= A)
        if fw:
            V, d, alpha_max, slope, drop = M, u-w, w.new_tensor(1.), G, active
        else:
            V = weighted_information(F, v.expand(K, -1), max_elements=max(1_000_000, F.numel()))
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
    master: str = "frank_wolfe",
    hessians_center: Callable[[torch.Tensor], torch.Tensor] | None = None,
    hessian_lipschitz: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor | float | int | str]:
    """Branch-and-bound maximin D- or A-optimal design over a parameter box (P9 gate §195 (b), §197 (d), §204, §215, §285, §289, §313, §316).

    Certifies tau* in [lower, upper] in standardized log-efficiency units:
    ``(log det M - phi) / p`` for D, ``log(Phi* / Phi)`` for A.
    A with ``whiten=True`` uses §285 and §289 (and §313 when ``hessians_center`` and ``hessian_lipschitz`` are given).
    D uses §316 when ``hessians_center`` and ``hessian_lipschitz`` are given (any ``whiten``).
    Float64 bounds, not interval certificates; worst-case O(eps^-d) boxes (§197 (e)).
    """
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    if master not in ("frank_wolfe", "interior"):
        raise ValueError("master must be 'frank_wolfe' or 'interior'")
    if metric_hessian_bounds is not None and not whiten:
        raise ValueError("metric_hessian_bounds requires whiten=True")
    if (hessians_center is None) != (hessian_lipschitz is None):
        raise ValueError("hessians_center and hessian_lipschitz must both be provided or both omitted")
    if hessians_center is not None and criterion == "A" and not whiten:
        raise ValueError("hessians_center and hessian_lipschitz require whiten=True for criterion='A'")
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

    def make_box(lo: torch.Tensor, hi: torch.Tensor):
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
        if hessians_center is not None:
            assert hessian_lipschitz is not None
            d_dim = int(lo.shape[0])
            H0 = hessians_center(c)
            if H0.shape != (m_ref, p_ref, d_dim, d_dim) or H0.dtype != torch.float64:
                raise ValueError("hessians_center(theta) must return float64 (m, p, d, d)")
            HL = hessian_lipschitz(lo, hi)
            if HL.shape != (m_ref,) or HL.dtype != torch.float64:
                raise ValueError("hessian_lipschitz(lo, hi) must return float64 (m,)")
        else:
            H0, HL = None, None
        if master == "interior" and criterion == "D":
            r = _maximin_interior(Fc[None], "D", None, Fc.new_zeros(1), Fc.new_ones(1), 1e-9, 200)
            if r["ratio_bound"] >= 1.0 - 1e-8:
                v = r["weights"]
                loc_val, loc_bnd = d_optimality(weighted_information(Fc, v, max_elements=max(1_000_000, Fc.numel()))), float(r["ratio_bound"])
            else:
                r_loc = approximate_design(Fc, "D", tol=1e-12)
                v = r_loc["weights"]
                loc_val, loc_bnd = d_optimality(weighted_information(Fc, v, max_elements=max(1_000_000, Fc.numel()))), float(r_loc["efficiency_bound"])
        else:
            r_loc = approximate_design(Fc, criterion, tol=1e-12)
            v = r_loc["weights"]
            loc_val = (-a_optimality(weighted_information(Fc, v, max_elements=max(1_000_000, Fc.numel()))) if master == "interior" else None)
            loc_bnd = float(r_loc["efficiency_bound"]) if master == "interior" else None
        assert isinstance(v, torch.Tensor)
        ref = Fc.T @ (v[:, None] * Fc) if criterion == "D" else v
        return (lo, hi, hw, Fc, J0, Hb, ref, loc_val, loc_bnd, H0, HL)

    boxes = [make_box(lower.clone(), upper.clone())]
    best_lower, best_upper = float("-inf"), float("inf")
    best_w: torch.Tensor | None = None
    for rnd in range(1, max_rounds + 1):
        F_stack = torch.stack([b[3] for b in boxes], dim=0)
        if master == "interior":
            local = torch.stack([b[7] for b in boxes])
            bounds = lower.new_tensor([b[8] for b in boxes])
            res = _maximin_interior(F_stack, criterion, None, local, bounds, tol, 10_000)
            if not _fin(float(res["ratio_bound"])):
                res = maximin_design(F_stack, criterion, tol=tol, method="frank_wolfe")
        else:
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
                    hessians0=b[9],
                    hessian_lipschitz=b[10],
                )["lower"]
                for b in boxes
            ]
        else:
            L_vals = [
                box_a_bound(
                    b[3], b[4], b[5], w_t, b[2], reference_weights=b[6],
                    second_order=whiten,
                    tangent_dual=whiten,
                    hessian_metric=(None if metric_hessian_bounds is None else (lambda C, lo=b[0], hi=b[1]: metric_hessian_bounds(lo, hi, C))),
                    hessians0=b[9],
                    hessian_lipschitz=b[10],
                )["l_a"]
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
