"""Continuous quadratic-design certificates from P4_GATE §166 and §173."""
import torch

from ._validation import budget, integer
from .approximate import approximate_design
from .certificates.continuous import (
    _ball_taylor_level as _ball_taylor_level,
    _bernstein_max as _bernstein_max,
    ball_certificate as ball_certificate,
    box_certificate as box_certificate,
    simplex_certificate as simplex_certificate,
)
from .features import polynomial_features


def _vertex_alpha(d, h, p, C, criterion):
    if criterion == "D":
        return (d-p)/(p*(d-1)) if d > p else 0.
    if h <= C:
        return 0.
    a, b, gap = C*d*d-h*d, 2*(C*d-h), h-C
    t = 2*gap/(b+(b*b+4*a*gap)**.5)
    return t/(1+t)


def continuous_design(k: int, criterion: str = "D", *, B: torch.Tensor | None = None,
                      X0: torch.Tensor | None = None, tol: float = 1e-6, max_iter: int = 200,
                      depth: int = 3, max_depth: int = 6,
                      max_elements: int = 10_000_000) -> dict[str, torch.Tensor | float | int | str]:
    """Full quadratic vertex-direction design on [-1,1]^k (P4_GATE §168).

    Float64 bounds, not interval certificates. I requires positive-definite B.
    Memory is at most max_elements coefficients per tile; work is (5*2**depth)**k.
    `value` is log det M for D and -tr(B M^-1) for A/I (the `approximate_design` sign).
    """
    integer(k, "k"); integer(max_iter, "max_iter", 0)
    integer(depth, "depth", 0); integer(max_depth, "max_depth", 0)
    if k > 6 or type(tol) not in (float, int) or not 0 < tol < 1 or depth > max_depth:
        raise ValueError("require k<=6, 0<tol<1 and 0<=depth<=max_depth")
    budget((5*2**max_depth,), max_elements)
    p = 1+2*k+k*(k-1)//2
    if X0 is not None and (not isinstance(X0, torch.Tensor) or X0.ndim != 2
                           or X0.shape[1] != k or len(X0) < p):
        raise ValueError("X0 must have shape (s,k), s>=p")
    device = X0.device if X0 is not None else B.device if isinstance(B, torch.Tensor) else "cpu"
    axis = torch.tensor([-1., 0., 1.], dtype=torch.float64, device=device)
    X = torch.cartesian_prod(*[axis]*k).reshape(-1, k) if X0 is None else X0.clone()
    weights = X.new_full((len(X),), 1/len(X))
    box_certificate(X, weights, criterion, B=B, depth=depth, max_elements=max_elements)
    if criterion == "I":
        torch.linalg.cholesky(B)
    if criterion != "I":
        B = torch.eye(p, dtype=X.dtype, device=X.device)
    for it in range(max_iter+1):
        F = polynomial_features(X, 2, max_elements=len(X)*p)
        L = torch.linalg.cholesky(F.mT@(weights[:, None]*F))
        H = torch.cholesky_inverse(L)
        Q = H if criterion == "D" else H@H if criterion == "A" else H@B@H
        C = float(H.trace() if criterion == "A" else (B@H).trace())
        value = float(2*L.diagonal().log().sum()) if criterion == "D" else -C
        tau = p if criterion == "D" else C
        upper, flat = _bernstein_max(Q, k, depth, X, max_elements)
        bound = tau/upper
        reason = "target" if bound >= 1-tol else "max_iter" if it == max_iter else ""
        if reason:
            break
        side, h = 5*2**depth, 2/2**depth
        centre, greville = [], []
        for _ in range(k):
            row = flat % side; flat //= side
            lo = -1+(row//5)*h
            centre.append(lo+h/2); greville.append(lo+(row%5)*h/4)
        points = X.new_tensor([centre[::-1], greville[::-1]])
        features = polynomial_features(points, 2)
        scores = (features*(features@Q)).sum(1)
        best = int(scores.argmax()); v, point = features[best], points[best]
        if float(scores[best]) <= tau:
            if depth < max_depth:
                depth += 1
                continue
            reason = "depth_cap"
            break
        alpha = _vertex_alpha(float(v@H@v), float(scores[best]), p, C, criterion)
        weights = (1-alpha)*weights
        same = (X-point).abs().amax(1) <= 1e-12
        if bool(same.any()):
            weights[same.nonzero()[0, 0]] += alpha
        else:
            X = torch.cat((X, point[None])); weights = torch.cat((weights, weights.new_tensor([alpha])))
        F = polynomial_features(X, 2, max_elements=len(X)*p)
        L = torch.linalg.cholesky(F.mT@(weights[:, None]*F))
        before = float(2*L.diagonal().log().sum() if criterion == "D" else
                       -torch.cholesky_solve(B, L).trace())
        r = approximate_design(F, criterion, B=B if criterion == "I" else None, initial_weights=weights)
        if float(r["value"]) >= before:
            weights = r["weights"]
        keep = weights != 0
        X, weights = X[keep], weights[keep]
    return dict(X=X, weights=weights, value=value, upper=upper,
                efficiency_bound=bound, depth=depth, iterations=it, reason=reason)
