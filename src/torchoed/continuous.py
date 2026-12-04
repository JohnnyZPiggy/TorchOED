"""Continuous quadratic-design certificates from P4_GATE §166."""
import torch

from ._validation import budget, integer
from .features import polynomial_features


def box_certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *,
                    B: torch.Tensor | None = None, depth: int = 3,
                    max_elements: int = 10_000_000) -> dict[str, float]:
    """Bernstein box bound for full quadratic designs on [-1,1]^k (P4_GATE §166).

    Float64 bounds, not interval certificates; memory is (5*2**depth)**k entries.
    Only q=2 models are supported, using fixed n=4 sensitivity coefficients.
    I requires a nonzero symmetric PSD moment matrix in polynomial_features order.
    """
    if (not isinstance(X, torch.Tensor) or X.dtype != torch.float64 or X.ndim != 2
            or not 1 <= X.shape[1] <= 6 or not bool(torch.isfinite(X).all())
            or bool((X.abs() > 1).any())):
        raise ValueError("X must be finite float64 (s,k), 1<=k<=6, inside [-1,1]")
    if (not isinstance(weights, torch.Tensor) or weights.dtype != X.dtype
            or weights.device != X.device or weights.shape != (len(X),)
            or not bool(torch.isfinite(weights).all()) or bool((weights < 0).any())
            or abs(float(weights.sum()) - 1) > 1e-12):
        raise ValueError("weights must match X, be nonnegative and sum to 1")
    if criterion not in ("D", "A", "I") or (criterion != "I" and B is not None):
        raise ValueError("criterion must be D/A/I; B is only used for I")
    integer(depth, "depth", 0)
    k = X.shape[1]
    budget(((5 * 2**depth),) * k, max_elements)
    F = polynomial_features(X, 2, max_elements=max_elements)
    p = F.shape[1]
    if criterion == "I":
        if (not isinstance(B, torch.Tensor) or B.dtype != X.dtype or B.device != X.device
                or B.shape != (p, p) or not bool(torch.isfinite(B).all())
                or not torch.allclose(B, B.mT) or bool((torch.linalg.eigvalsh(B) < 0).any())
                or not bool(B.abs().any())):
            raise ValueError("I requires nonzero symmetric PSD float64 B matching X")
    M = F.mT @ (weights[:, None] * F)
    L, info = torch.linalg.cholesky_ex(M)
    if info.item():
        raise ValueError("design information must be positive definite")
    H = torch.cholesky_inverse(L)
    Q = H if criterion == "D" else H @ H if criterion == "A" else H @ B @ H
    value = float(2 * L.diagonal().log().sum() if criterion == "D" else
                  H.trace() if criterion == "A" else (B @ H).trace())
    unit = torch.eye(k, dtype=torch.int64, device=X.device)
    i, j = torch.triu_indices(k, k, offset=1, device=X.device)
    exponents = torch.cat((unit.new_zeros((1, k)), unit, 2 * unit, unit[i] + unit[j]))
    sums = exponents[:, None, :] + exponents[None, :, :]
    indices = (sums * unit.new_tensor([5**i for i in range(k-1, -1, -1)])).sum(-1)
    power = X.new_zeros((5,) * k)
    power.view(-1).scatter_add_(0, indices.flatten(), Q.flatten())
    choose = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1), (1, 4, 6, 4, 1))
    T = X.new_tensor([[choose[a][b]*2**b*(-1)**(a-b) if b<=a else 0
                       for a in range(5)] for b in range(5)])
    A = X.new_tensor([[choose[j][a]/choose[4][a] if a<=j else 0
                       for a in range(5)] for j in range(5)])
    left = X.new_tensor([[choose[j][i]/2**j if i<=j else 0
                          for i in range(5)] for j in range(5)])
    right = X.new_tensor([[choose[4-j][i-j]/2**(4-j) if i>=j else 0
                           for i in range(5)] for j in range(5)])
    leaves = [torch.eye(5, dtype=X.dtype, device=X.device)]
    for _ in range(depth):
        leaves = [child @ parent for parent in leaves for child in (left, right)]
    transform = torch.cat(leaves) @ A @ T
    for axis in range(k):
        power = torch.tensordot(transform, power, dims=([1], [axis])).movedim(0, axis)
    upper = float(power.max())
    return dict(upper=upper, efficiency_bound=(p if criterion == "D" else value)/upper,
                value=value)
