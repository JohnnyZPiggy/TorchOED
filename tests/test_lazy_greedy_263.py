"""Tests for P14 gate §263 lazy and stochastic greedy (select_subset_greedy)."""

from itertools import combinations
import math

import torch

from torchoed.selection import select_subset_greedy, select_subset_groups


def _logdet_obj(X: torch.Tensor, idx: list[int] | tuple[int, ...], ridge: float) -> float:
    eye = torch.eye(X.shape[1], dtype=torch.float64)
    return 0.0 if not idx else float(torch.linalg.slogdet(eye + (X[list(idx)].T @ X[list(idx)]) / ridge).logabsdet.item())


def _naive_greedy(X: torch.Tensor, k: int, ridge: float, groups: torch.Tensor | None, quotas: torch.Tensor | None) -> list[int]:
    m, chosen, b, excess = X.shape[0], [], 0 if quotas is None else k - int(quotas.sum().item()), 0
    counts = [] if quotas is None else [0] * int(quotas.numel())
    for _ in range(k):
        cands = [j for j in range(m) if j not in chosen and (groups is None or excess < b or (int(groups[j]) >= 0 and counts[int(groups[j])] < int(quotas[int(groups[j])])))]
        best_j = max(cands, key=lambda j: _logdet_obj(X, chosen + [j], ridge))
        chosen.append(best_j)
        if groups is not None:
            g = int(groups[best_j])
            excess += 1 if g < 0 else int(counts[g] >= int(quotas[g]))
            if g >= 0:
                counts[g] += 1
    return chosen


def test_lazy_plain_oracle_and_certificates():
    for seed in range(20):
        g = torch.Generator().manual_seed(2630 + seed)
        m, r, k = int(torch.randint(6, 13, (1,), generator=g)), int(torch.randint(2, 5, (1,), generator=g)), int(torch.randint(2, 5, (1,), generator=g))
        ridge, X = (0.5, 1.0, 2.0)[seed % 3], torch.randn(m, r, generator=g, dtype=torch.float64)
        groups = quotas = None
        if seed >= 10:
            groups = torch.randint(-1, 2, (m,), generator=g, dtype=torch.int64)
            groups[:2], groups[2:4], quotas = 0, 1, torch.tensor([1, 1], dtype=torch.int64)
        rl = select_subset_greedy(X, k, ridge=ridge, method="lazy", groups=groups, quotas=quotas)
        rp = select_subset_greedy(X, k, ridge=ridge, method="plain", groups=groups, quotas=quotas)
        assert rl["subset"].tolist() == rp["subset"].tolist() == _naive_greedy(X, k, ridge, groups, quotas)
        if groups is not None:
            assert sorted(rl["subset"].tolist()) == select_subset_groups(X, k, groups, quotas, ridge=ridge)["subset"].tolist()
        opt = max(_logdet_obj(X, c, ridge) for c in combinations(range(m), k)
                  if groups is None or all(sum(1 for i in c if int(groups[i]) == t) >= int(quotas[t]) for t in range(int(quotas.numel()))))
        assert rl["upper"] >= opt - 1e-12 and rl["upper_stale"] >= opt - 1e-12 and rp["upper"] >= opt - 1e-12


def test_exact_certificate_263d():
    X = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    res = select_subset_greedy(X, 2, ridge=1.0, method="lazy")
    assert set(res["subset"].tolist()) == {0, 2}
    assert abs(res["objective"] - math.log(4.0)) <= 1e-12 and abs(res["upper"] - math.log(6.0)) <= 1e-12


def test_stochastic_greedy_expectation_bound():
    X = torch.randn(40, 3, generator=torch.Generator().manual_seed(263), dtype=torch.float64)
    opt = max(_logdet_obj(X, c, 1.0) for c in combinations(range(40), 3))
    vals = [select_subset_greedy(X, 3, ridge=1.0, method="stochastic", eta=0.1, generator=torch.Generator().manual_seed(s))["objective"] for s in range(50)]
    assert sum(vals) / len(vals) >= (1.0 - math.exp(-1.0) - 0.1) * opt


def test_lazy_speedup_2000x8():
    X = torch.randn(2000, 8, generator=torch.Generator().manual_seed(1414), dtype=torch.float64)
    rl, rp = select_subset_greedy(X, 20, ridge=1.0, method="lazy"), select_subset_greedy(X, 20, ridge=1.0, method="plain")
    assert rl["subset"].tolist() == rp["subset"].tolist()
    assert rp["evaluations"] == sum(2000 - t for t in range(20)) and rl["evaluations"] < rp["evaluations"]


def test_batched_lazy_3000x16():
    X = torch.randn(3000, 16, generator=torch.Generator().manual_seed(2631), dtype=torch.float64)
    rl, rp = select_subset_greedy(X, 30, ridge=1.0, method="lazy"), select_subset_greedy(X, 30, ridge=1.0, method="plain")
    assert rl["subset"].tolist() == rp["subset"].tolist()
    assert rl["upper_stale"] >= rl["upper"] - 1e-12
    assert rl["evaluations"] < rp["evaluations"]
