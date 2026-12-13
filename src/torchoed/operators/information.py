"""Homoscedastic linear information, with exact observation-event IDs."""
import torch

from .._validation import budget, floating


def _reject(invalid, reason):
    if bool(invalid.any()):
        where = (f" at batch index {invalid.nonzero()[0, 0].item()}"
                 if invalid.ndim else "")
        raise ValueError(reason + where)


def _features(F, max_elements):
    if not isinstance(F, torch.Tensor):
        raise TypeError("F must be a torch.Tensor")
    floating(F.dtype)
    if F.ndim not in (2, 3) or F.shape[-1] < 1 or (F.ndim == 3 and F.shape[0] == 0):
        raise ValueError("F must be (m,p) or (B,m,p), p>=1 and B>=1")
    budget(F.shape, max_elements)
    budget((*F.shape[:-2], F.shape[-1], F.shape[-1]), max_elements)
    _reject(~torch.isfinite(F).all(dim=(-2, -1)), "nonfinite F")


def _finite_output(M):
    _reject(~torch.isfinite(M).all(dim=(-2, -1)), "information overflow/nonfinite output")
    return M


def _exact_rows(F, ids, normalized=False, allow_repeats=False, max_elements=1_000_000):
    _features(F, max_elements)
    if type(normalized) is not bool or type(allow_repeats) is not bool:
        raise TypeError("normalized and allow_repeats must be bool")
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64:
        raise TypeError("ids must be an int64 torch.Tensor")
    if ids.device != F.device:
        raise ValueError("ids and F must have the same device")
    if ids.ndim != F.ndim - 1 or ids.shape[:-1] != F.shape[:-2]:
        raise ValueError("ids must match F exactly: (n,) or (B,n); no broadcasting")
    n = ids.shape[-1]
    budget((*ids.shape, F.shape[-1]), max_elements)
    if normalized and n == 0:
        raise ValueError("normalized information requires n>0")
    _reject(((ids < 0) | (ids >= F.shape[-2])).any(dim=-1), "ID out of range")
    if not allow_repeats:
        ordered = ids.sort(dim=-1).values
        _reject((ordered[..., 1:] == ordered[..., :-1]).any(dim=-1), "duplicate ID")
    if F.ndim == 2:
        return F[ids]
    return torch.gather(F, 1, ids[..., None].expand(-1, -1, F.shape[-1]))


def exact_information(F: torch.Tensor, ids: torch.Tensor, *, normalized: bool = False, allow_repeats: bool = False,
                      max_elements: int = 1_000_000) -> torch.Tensor:
    """Raw X.T@X, optionally divided by event count; never implicit repeats."""
    X = _exact_rows(F, ids, normalized, allow_repeats, max_elements)
    M = X.mT @ X
    return _finite_output(M / X.shape[-2] if normalized else M)


def _gram(F, w):
    return F.mT @ (w[..., None] * F)


def _gram_float32(F: torch.Tensor, w: torch.Tensor, chunk: int = 4096) -> tuple[torch.Tensor, float]:
    """§246 assembly bound for float32 inputs only; TF32 is not covered."""
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    m, p = F.shape
    F32, w32 = F.float(), w.float()
    H = F.new_zeros((p, p), dtype=torch.float64)
    for rows, weights in zip(F32.split(chunk), w32.split(chunk)):
        H += (rows * weights[:, None]).mT @ rows
    b, k = min(m, chunk), (m + chunk - 1) // chunk
    units = torch.tensor([2**-24, 2**-53], dtype=torch.float64).log1p()
    c = float(((b + 4) * units[0] + (k - 1) * units[1]).expm1())
    return H.tril() + H.tril(-1).mT, c


def weighted_information(F: torch.Tensor, w: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Probability-weighted information, not sample counts; no dense diagonal."""
    _features(F, max_elements)
    if not isinstance(w, torch.Tensor):
        raise TypeError("w must be a torch.Tensor")
    if w.dtype != F.dtype or w.device != F.device:
        raise ValueError("w and F must have identical dtype and device")
    if w.shape != F.shape[:-1]:
        raise ValueError("w must match (m,) or (B,m); no broadcasting")
    _reject((~torch.isfinite(w) | (w < 0)).any(dim=-1), "weights must be finite and nonnegative")
    tolerance = 64 * torch.finfo(F.dtype).eps
    _reject((w.sum(dim=-1) - 1).abs() > tolerance, "weights must sum to 1")
    return _finite_output(_gram(F, w))
