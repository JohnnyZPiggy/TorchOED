"""Maximization-oriented D/A/E/c/G/V/I scores without implicit regularization."""
import torch

from .._validation import budget, floating
from ..operators.information import _reject, exact_information
from ..operators.spectral import _cholesky_logdet


def _symmetric(M, max_elements):
    if not isinstance(M, torch.Tensor):
        raise TypeError("M must be a torch.Tensor")
    floating(M.dtype)
    if (M.ndim not in (2, 3) or M.shape[-1] < 1 or M.shape[-2] != M.shape[-1]
            or (M.ndim == 3 and M.shape[0] == 0)):
        raise ValueError("M must be square (p,p) or (B,p,p), p>=1 and B>=1")
    budget(M.shape, max_elements)
    _reject(~torch.isfinite(M).all(dim=(-2, -1)), "nonfinite M")
    scale = M.abs().amax(dim=(-2, -1))
    tolerance = 64 * M.shape[-1] * torch.finfo(M.dtype).eps * scale
    _reject((M - M.mT).abs().amax(dim=(-2, -1)) > tolerance, "M must be symmetric")
    # Average only within the accepted rounding tolerance; avoids triangle bias.
    return M * 0.5 + M.mT * 0.5, tolerance


def _cholesky(M, max_elements):
    symmetric, tolerance = _symmetric(M, max_elements)
    L, info = torch.linalg.cholesky_ex(symmetric)
    _reject(info != 0, "M must be positive definite (Cholesky failed)")
    # Roundoff can give exactly singular Gram matrices a successful factorization.
    pivots = L.diagonal(dim1=-2, dim2=-1).square()
    _reject((pivots <= tolerance[..., None]).any(dim=-1),
            "M is numerically singular/ill-conditioned (Cholesky pivot threshold)")
    return L


def _score(value):
    _reject(~torch.isfinite(value), "criterion overflow/nonfinite output")
    return value


def d_optimality(M: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Maximize logdet(M); singular/indefinite input raises ValueError."""
    L = _cholesky(M, max_elements)
    return _score(_cholesky_logdet(L))


def a_optimality(M: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Maximize -trace(M^-1), evaluated through Cholesky solves, not inverse."""
    L = _cholesky(M, max_elements)
    identity = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device).expand(L.shape)
    solution = torch.cholesky_solve(identity, L)
    return _score(-solution.diagonal(dim1=-2, dim2=-1).sum(dim=-1))


def e_optimality(M: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Maximize minimum eigenvalue; numerical PSD zeros allowed, no ridge."""
    symmetric, tolerance = _symmetric(M, max_elements)
    value = torch.linalg.eigvalsh(symmetric)[..., 0]
    _reject(value < -tolerance, "M must be positive semidefinite")
    return _score(value.clamp_min(0))


def c_optimality(M: torch.Tensor, c: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Maximize -c.T M^-1 c on numerical SPD matrices; no broadcasting."""
    if not isinstance(M, torch.Tensor) or not isinstance(c, torch.Tensor):
        raise TypeError("M and c must be torch.Tensor objects")
    floating(M.dtype)
    floating(c.dtype)
    if c.dtype != M.dtype:
        raise TypeError("c must have the same dtype as M")
    if c.device != M.device:
        raise ValueError("c must have the same device as M")
    if (M.ndim not in (2, 3) or M.shape[-1] < 1 or M.shape[-2] != M.shape[-1]
            or (M.ndim == 3 and M.shape[0] == 0)):
        raise ValueError("M must be square (p,p) or (B,p,p), p>=1 and B>=1")
    if c.shape != M.shape[:-1]:
        raise ValueError("c must have matched shape (p,) or (B,p); no broadcasting")
    budget(M.shape, max_elements)
    budget(c.shape, max_elements)
    _reject(~torch.isfinite(c).all(dim=-1), "nonfinite c")
    _reject((c == 0).all(dim=-1), "zero contrast c")
    L = _cholesky(M, max_elements)
    y = torch.linalg.solve_triangular(L, c.unsqueeze(-1), upper=False)
    return _score(-y.square().sum(dim=(-2, -1)))


def _prediction(M, F, max_elements):
    L = _cholesky(M, max_elements)
    if not isinstance(F, torch.Tensor): raise TypeError("F must be a tensor")
    if F.dtype != M.dtype: raise TypeError("F must have M's dtype")
    if F.device != M.device: raise ValueError("F must have M's device")
    if F.ndim != M.ndim or F.shape[:-2] != M.shape[:-2] or F.shape[-1] != M.shape[-1] or F.shape[-2] < 1:
        raise ValueError("F must have matched shape (m,p) or (B,m,p), m>=1")
    budget(F.shape, max_elements)
    _reject(~torch.isfinite(F).all(dim=(-2,-1)), "nonfinite F")
    return torch.linalg.solve_triangular(L, F.mT, upper=False).square().sum(dim=-2)


def g_optimality(M: torch.Tensor, F: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Maximize negative maximum prediction variance. p/(-G) is efficiency only
    for M=X.T@X/n with every X row in F; omitting rows can give a ratio above 1.
    """
    return _score(-_prediction(M, F, max_elements).amax(dim=-1))


def distinct_d_efficiency_bound(F: torch.Tensor, ids: torch.Tensor, *,
                                max_elements: int = 1_000_000) -> torch.Tensor:
    """§156 D-efficiency lower bound against n-distinct-ID designs only."""
    M = exact_information(F, ids, max_elements=max_elements)
    leverage = _prediction(M, F, max_elements)
    total = leverage.topk(ids.shape[-1], dim=-1).values.sum(dim=-1)
    return _score((F.shape[-1] / total).clamp(max=1))


def v_optimality(M: torch.Tensor, F: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Maximize negative candidate-average prediction variance; no broadcasting."""
    return _score(-_prediction(M, F, max_elements).mean(dim=-1))


def i_optimality(M: torch.Tensor, W: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Maximize -trace(M^-1 W); W is symmetric PSD (PSD is not checked)."""
    L = _cholesky(M, max_elements)
    if not isinstance(W, torch.Tensor): raise TypeError("W must be a tensor")
    if W.dtype != M.dtype: raise TypeError("W must have M's dtype")
    if W.device != M.device or W.shape != M.shape: raise ValueError("W must match M's shape and device")
    W, _ = _symmetric(W, max_elements)
    return _score(-torch.cholesky_solve(W, L).diagonal(dim1=-2,dim2=-1).sum(dim=-1))


def _scenario_stats(F: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = F.shape[-1]
    L = torch.linalg.cholesky((F * w[:, None]).transpose(-1, -2) @ F)
    l = (_cholesky_logdet(L) - c) / p
    Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
    return l, (Z * Z).sum(-2) / p
