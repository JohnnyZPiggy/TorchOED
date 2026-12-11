import itertools
import math
import time
import pytest
import torch

from torchoed import sensor_round
from torchoed.selection import select_subset


def _dense_psi(X: torch.Tensor, subset: list[int] | torch.Tensor, ridge: float) -> float:
    Xs = X[subset]
    d = X.shape[1]
    M = ridge * torch.eye(d, dtype=torch.float64) + Xs.T @ Xs
    return float(torch.linalg.slogdet(M).logabsdet.item() - d * math.log(ridge))


def test_select_subset_exhaustive_oracle() -> None:
    g = torch.Generator().manual_seed(1501)
    cases = [
        (8, 2, 2, 0.1), (8, 2, 3, 1.0), (8, 3, 2, 0.1), (8, 3, 3, 1.0), (8, 5, 3, 1.0),
        (9, 2, 3, 0.1), (9, 3, 3, 1.0), (9, 5, 2, 0.1), (10, 2, 3, 1.0), (10, 3, 3, 0.1),
        (10, 5, 3, 1.0), (10, 3, 4, 1.0), (11, 2, 3, 0.1), (11, 3, 3, 1.0), (12, 5, 3, 0.1),
    ]
    factor = 1.0 - 1.0 / math.e
    for m, d, k, ridge in cases:
        X = torch.randn(m, d, generator=g, dtype=torch.float64)
        res = select_subset(X, k, ridge=ridge)
        sub = res["subset"]
        assert isinstance(sub, torch.Tensor) and sub.shape == (k,)
        assert abs(float(res["value"]) - _dense_psi(X, sub, ridge)) < 1e-10
        best_int = max(_dense_psi(X, list(c), ridge) for c in itertools.combinations(range(m), k))
        assert float(res["value"]) <= best_int + 1e-10
        assert best_int <= float(res["upper"]) + 1e-10
        assert float(res["greedy_value"]) >= factor * best_int - 1e-10


def test_select_subset_reuse_equivalence_with_sensor_round() -> None:
    g = torch.Generator().manual_seed(205)
    for m, d, k, ridge in [(12, 4, 4, 1.0), (15, 5, 5, 0.25), (10, 3, 3, 2.0)]:
        X = torch.randn(m, d, generator=g, dtype=torch.float64)
        res = select_subset(X, k, ridge=ridge)
        ref = sensor_round(X @ X.T / ridge, k)
        assert abs(float(res["greedy_value"]) - float(ref["greedy_value"])) < 1e-10


def test_select_subset_scale_smoke_and_validation() -> None:
    g = torch.Generator().manual_seed(50000)
    X = torch.randn(50_000, 16, generator=g, dtype=torch.float64)
    t0 = time.perf_counter()
    res = select_subset(X, 32, ridge=1.0)
    dt = time.perf_counter() - t0
    assert dt < 10.0, f"took {dt:.2f}s"
    assert math.isfinite(float(res["loss"])) and float(res["loss"]) >= -1e-10
    with pytest.raises(ValueError):
        select_subset(torch.randn(5, 3), 0)
    with pytest.raises(ValueError):
        select_subset(torch.randn(5, 3), 6)
    with pytest.raises(ValueError):
        select_subset(torch.randn(5, 3), 2, ridge=0.0)
