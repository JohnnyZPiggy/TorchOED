"""Tests for §259 group-coverage logdet selection (`select_subset_groups`)."""

import itertools

import pytest
import torch

from torchoed.selection import _quota_oracle, select_subset_groups


def _logdet_obj(X: torch.Tensor, subset: list[int] | tuple[int, ...], ridge: float) -> float:
    r = X.shape[1]
    eye = torch.eye(r, dtype=torch.float64)
    if not subset:
        return 0.0
    Xs = X[list(subset)]
    return float(torch.linalg.slogdet(eye + (Xs.T @ Xs) / ridge).logabsdet.item())


def test_oracle_259_d():
    X = torch.randn(12, 4, generator=torch.Generator().manual_seed(1414), dtype=torch.float64)
    groups = torch.full((12,), -1, dtype=torch.int64)
    groups[[0, 2, 4, 6]] = 0
    groups[[8, 9, 10]] = 1
    quotas = torch.tensor([2, 1], dtype=torch.int64)
    res = select_subset_groups(X, 4, groups, quotas, ridge=1.0)
    assert res["subset"].tolist() == [0, 1, 4, 10]
    assert abs(res["value"] - 5.417689342558859) <= 1e-12
    assert res["upper"] <= 7.438792168413009 + 1e-9
    assert res["upper"] >= 5.833597005101925 - 1e-9
    assert res["counts"].tolist() == [2, 1]


def test_exact_enumeration_oracle_and_linear_oracle():
    ridges = [0.5, 1.0, 2.0]
    for seed in range(20):
        gen = torch.Generator().manual_seed(2590 + seed)
        m = int(torch.randint(7, 13, (1,), generator=gen).item())
        r = int(torch.randint(2, 5, (1,), generator=gen).item())
        k = int(torch.randint(2, min(6, m + 1), (1,), generator=gen).item())
        ridge = ridges[seed % len(ridges)]
        X = torch.randn(m, r, generator=gen, dtype=torch.float64)
        groups = torch.randint(-1, 2, (m,), generator=gen, dtype=torch.int64)
        g0, g1 = int((groups == 0).sum().item()), int((groups == 1).sum().item())
        q0 = int(torch.randint(0, min(g0, k) + 1, (1,), generator=gen).item())
        q1 = int(torch.randint(0, min(g1, k - q0) + 1, (1,), generator=gen).item())
        quotas = torch.tensor([q0, q1], dtype=torch.int64)

        feasible = [
            sub for sub in itertools.combinations(range(m), k)
            if int((groups[list(sub)] == 0).sum().item()) >= q0
            and int((groups[list(sub)] == 1).sum().item()) >= q1
        ]
        opt = max(_logdet_obj(X, sub, ridge) for sub in feasible)
        res = select_subset_groups(X, k, groups, quotas, ridge=ridge)
        assert int(res["subset"].numel()) == k
        assert int(res["counts"][0].item()) >= q0 and int(res["counts"][1].item()) >= q1
        assert res["value"] >= 0.5 * opt - 1e-12
        assert res["upper"] >= opt - 1e-9

        s = torch.randn(m, generator=gen, dtype=torch.float64)
        z = _quota_oracle(s, groups, quotas, k)
        best_lin = max(float(s[list(sub)].sum().item()) for sub in feasible)
        assert abs(float((z * s).sum().item()) - best_lin) <= 1e-12


def test_no_groups_matches_unconstrained_greedy():
    for seed in range(5):
        gen = torch.Generator().manual_seed(2599 + seed)
        m, r, k = 15, 4, 5
        X = torch.randn(m, r, generator=gen, dtype=torch.float64)
        groups = torch.full((m,), -1, dtype=torch.int64)
        quotas = torch.empty((0,), dtype=torch.int64)
        res = select_subset_groups(X, k, groups, quotas, ridge=1.0)

        chosen: list[int] = []
        for _ in range(k):
            best_i, best_v = -1, -float("inf")
            for i in range(m):
                if i not in chosen:
                    v = _logdet_obj(X, chosen + [i], 1.0)
                    if v > best_v:
                        best_i, best_v = i, v
            chosen.append(best_i)
        assert res["subset"].tolist() == sorted(chosen)


def test_validation():
    X = torch.randn(6, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="quota"):
        select_subset_groups(X, 2, torch.zeros(6, dtype=torch.int64), torch.tensor([3], dtype=torch.int64))
