"""Tests for §258 cost-aware logdet subset selection with relaxation certificate (#1788)."""

import itertools
import math

import torch

from torchoed.selection import select_subset_budget


def test_select_budget_258g_oracle():
    X = torch.randn(12, 4, generator=torch.Generator().manual_seed(1414), dtype=torch.float64)
    res = select_subset_budget(X, torch.ones(12, dtype=torch.float64), 4.0, ridge=1.0)
    assert tuple(res["subset"].tolist()) == (1, 3, 7, 11)
    assert abs(res["value"] - 6.725064480930012) <= 1e-12
    assert res["upper"] >= 6.744399239 - 1e-9
    assert res["upper"] <= 6.80


def test_select_budget_exact_enumeration_oracle():
    gen = torch.Generator().manual_seed(258)
    ridges = (0.5, 1.0, 4.0)
    for idx in range(20):
        m = int(torch.randint(6, 13, (1,), generator=gen).item())
        r = int(torch.randint(2, 5, (1,), generator=gen).item())
        ridge = ridges[idx % len(ridges)]
        X = torch.randn(m, r, generator=gen, dtype=torch.float64)
        costs = 0.2 + 0.8 * torch.rand(m, generator=gen, dtype=torch.float64)
        budget = float(1.0 + 2.0 * torch.rand(1, generator=gen, dtype=torch.float64).item())

        eye = torch.eye(r, dtype=torch.float64)
        opt = 0.0
        for sz in range(1, m + 1):
            for comb in itertools.combinations(range(m), sz):
                if float(costs[list(comb)].sum().item()) <= budget:
                    Xs = X[list(comb)]
                    val = float(torch.logdet(eye + (Xs.T @ Xs) / ridge).item())
                    if val > opt:
                        opt = val

        res = select_subset_budget(X, costs, budget, ridge=ridge)
        assert res["cost"] <= budget + 1e-12
        assert res["value"] >= res["guarantee"] * opt - 1e-12
        assert res["upper"] >= opt - 1e-9


def test_select_budget_singleton_and_density_branch():
    X = torch.tensor([[2.0], [1.0], [10.0]], dtype=torch.float64)
    costs = torch.tensor([1.0, 0.5, 0.5], dtype=torch.float64)
    res = select_subset_budget(X, costs, 1.0, ridge=1.0)
    assert tuple(res["subset"].tolist()) == (1, 2)
    assert abs(res["value"] - math.log(102.0)) <= 1e-12
