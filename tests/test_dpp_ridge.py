"""Tests for ridge k-DPP in dpp_batch(ridge=...) (docs/P10_GATE.md §230)."""

from fractions import Fraction
import itertools
import math
import pytest
import torch
from torchoed import dpp_batch


def _det_fraction(mat: list[list[Fraction]]) -> Fraction:
    n, a, det = len(mat), [row[:] for row in mat], Fraction(1)
    for i in range(n):
        piv = next((r for r in range(i, n) if a[r][i] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != i:
            a[i], a[piv], det = a[piv], a[i], -det
        det *= a[i][i]
        for r in range(i + 1, n):
            f = a[r][i] / a[i][i]
            a[r][i:] = [a[r][c] - f * a[i][c] for c in range(i, n)]
    return det


def test_ridge_dpp_oracle_exact():
    X = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., -1.], [2., 0.]], dtype=torch.float64)
    gen = torch.Generator().manual_seed(2026)
    res0 = dpp_batch(X, 3, ridge=1.0, generator=gen)
    assert math.isclose(res0["log_normalizer"], math.log(133.0), rel_tol=1e-12, abs_tol=0.0)
    subsets = list(itertools.combinations(range(5), 3))
    exact_sub, exact_inc = [8, 8, 12, 12, 13, 13, 12, 17, 17, 21], [66, 74, 83, 83, 93]
    sub_counts, inc_counts, n_draws = {s: 0 for s in subsets}, [0] * 5, 20_000
    for _ in range(n_draws):
        idx = sorted(dpp_batch(X, 3, ridge=1.0, generator=gen)["indices"].tolist())
        sub_counts[tuple(idx)] += 1
        for i in idx:
            inc_counts[i] += 1
    for s, num in zip(subsets, exact_sub):
        p = num / 133.0
        assert abs(sub_counts[s] / n_draws - p) <= 4.0 * math.sqrt(p * (1.0 - p) / n_draws)
    for i, num in enumerate(exact_inc):
        p = num / 133.0
        assert abs(inc_counts[i] / n_draws - p) <= 4.0 * math.sqrt(p * (1.0 - p) / n_draws)


def test_ridge_dpp_normalizer_fraction():
    gen = torch.Generator().manual_seed(7)
    cases = [(6, 2, 4, Fraction(1, 2), False), (7, 3, 5, Fraction(2), False), (8, 3, 4, Fraction(1, 2), True), (5, 2, 5, Fraction(2), False), (6, 3, 2, Fraction(1, 2), False)]
    for m, d, k, lam, rank_def in cases:
        X_int = torch.randint(-2, 3, (m, d), generator=gen).tolist()
        if rank_def:
            for row in X_int:
                row[-1] = row[0]
        L = [[sum(Fraction(X_int[i][c] * X_int[j][c]) for c in range(d)) + (lam if i == j else 0) for j in range(m)] for i in range(m)]
        z_exact = sum(_det_fraction([[L[i][j] for j in s] for i in s]) for s in itertools.combinations(range(m), k))
        res = dpp_batch(torch.tensor(X_int, dtype=torch.float64), k, ridge=float(lam), generator=gen)
        assert math.isclose(res["log_normalizer"], math.log(float(z_exact)), rel_tol=1e-10, abs_tol=0.0)


def test_ridge_dpp_map_certificate():
    gen = torch.Generator().manual_seed(11)
    for t in range(30):
        m, d = int(torch.randint(4, 11, (), generator=gen)), int(torch.randint(1, 4, (), generator=gen))
        k = min(m - 1, d + 2) if t % 2 == 0 else int(torch.randint(1, m, (), generator=gen))
        lam = 0.1 + 2.9 * float(torch.rand((), generator=gen))
        X = torch.randn((m, d), dtype=torch.float64, generator=gen)
        L = X @ X.T + lam * torch.eye(m, dtype=torch.float64)
        opt = max(float(torch.linalg.slogdet(L[list(s)][:, list(s)]).logabsdet.item()) for s in itertools.combinations(range(m), k))
        res = dpp_batch(X, k, mode="map", ridge=lam)
        assert res["log_det"] <= opt + 1e-9 and opt <= res["log_upper"] + 1e-9
        shift = k * math.log(lam)
        assert (res["log_det"] - shift) >= (1.0 - (1.0 - 1.0 / k) ** k) * (opt - shift) - 1e-9


def test_ridge_dpp_scale_smoke():
    gen = torch.Generator().manual_seed(13)
    X = torch.randn((20_000, 16), dtype=torch.float64, generator=gen)
    rs = dpp_batch(X, 32, mode="sample", ridge=1.0, generator=gen)
    rm = dpp_batch(X, 32, mode="map", ridge=1.0)
    assert rs["indices"].shape == (32,) and rm["indices"].shape == (32,) and rm["log_gap"] >= -1e-9
    with pytest.raises(ValueError):
        dpp_batch(X[:5], 2, ridge=-0.1)
    with pytest.raises(ValueError):
        dpp_batch(X[:5], 2, ridge=1.0, given=torch.tensor([0]))
