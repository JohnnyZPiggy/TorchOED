"""Tests for V-optimal subset selection on embeddings (docs/P10_GATE.md §219)."""

import itertools
import pytest
import torch

from torchoed.selection import select_subset


def _phi_v_dense(X: torch.Tensor, idx: list[int], B: torch.Tensor, ridge: float) -> float:
    Xs = X[idx]
    M = ridge * torch.eye(X.shape[1], dtype=torch.float64) + Xs.T @ Xs
    return float(torch.trace(B @ torch.linalg.inv(M)).item())


def test_section_219_oracle() -> None:
    X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]], dtype=torch.float64)
    B = torch.tensor([[2.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    res = select_subset(X, 2, ridge=1.0, criterion="V", B=B)
    assert res["subset"].tolist() == [2, 3]
    assert abs(float(res["value"]) - 14.0 / 17.0) / (14.0 / 17.0) <= 1e-14
    assert abs(float(res["greedy_value"]) - 14.0 / 17.0) / (14.0 / 17.0) <= 1e-14
    rel_star = 0.813464882395153
    assert float(res["lower"]) <= rel_star + 1e-12
    res_tight = select_subset(X, 2, ridge=1.0, criterion="V", B=B, relax_iter=20_000, tol=0.0)
    assert rel_star - 1e-3 <= float(res_tight["lower"]) <= rel_star + 1e-12


def test_exhaustive_oracle_and_greedy_guarantee() -> None:
    gen = torch.Generator().manual_seed(219)
    for idx in range(20):
        m = 7 + (idx % 6)
        d = 2 + (idx % 4)
        k = 2 + (idx % 3)
        ridge = 0.1 if idx % 2 == 0 else 1.0
        X = torch.randn((m, d), generator=gen, dtype=torch.float64)
        if idx % 3 == 0:
            Z = torch.randn((d + 2, d), generator=gen, dtype=torch.float64)
            B = Z.T @ Z / (d + 2)
        elif idx % 3 == 1:
            r = max(1, d - 1)
            Z = torch.randn((r, d), generator=gen, dtype=torch.float64)
            B = Z.T @ Z / r
        else:
            v = torch.randn((d, 1), generator=gen, dtype=torch.float64)
            B = v @ v.T
        res = select_subset(X, k, ridge=ridge, criterion="V", B=B)
        sub = res["subset"].tolist()
        dense_val = _phi_v_dense(X, sub, B, ridge)
        assert abs(float(res["value"]) - dense_val) / max(1.0, dense_val) <= 1e-10
        best_bin = min(_phi_v_dense(X, list(c), B, ridge) for c in itertools.combinations(range(m), k))
        assert float(res["lower"]) <= best_bin + 1e-10
        assert best_bin <= float(res["value"]) + 1e-10
        comp = [j for j in range(m) if j not in sub]
        best_1swap = min(_phi_v_dense(X, [j if pos == p else v for pos, v in enumerate(sub)], B, ridge) for p in range(k) for j in comp)
        assert float(res["value"]) <= best_1swap + 1e-10 * max(1.0, best_1swap)
        tr_b_lam = float(torch.trace(B).item()) / ridge
        gamma = 1.0 / (1.0 + float(X.pow(2).sum(dim=1).max().item()) / ridge)
        f_g = tr_b_lam - float(res["greedy_value"])
        f_star = tr_b_lam - best_bin
        assert f_g >= (1.0 - (1.0 - gamma / k) ** k) * f_star - 1e-10


def test_scale_smoke() -> None:
    gen = torch.Generator().manual_seed(2190)
    X = torch.randn((50_000, 16), generator=gen, dtype=torch.float64)
    Zt = torch.randn((1000, 16), generator=gen, dtype=torch.float64)
    res = select_subset(X, 32, ridge=1.0, criterion="V", B=(Zt.T @ Zt) / 1000.0)
    assert float(res["lower"]) <= float(res["value"]) + 1e-10 and res["subset"].shape == (32,)


def test_validation_errors() -> None:
    X = torch.randn((10, 3), dtype=torch.float64)
    B = torch.eye(3, dtype=torch.float64)
    with pytest.raises(ValueError):
        select_subset(X, 2, criterion="V")
    with pytest.raises(ValueError):
        select_subset(X, 2, criterion="D", B=B)
