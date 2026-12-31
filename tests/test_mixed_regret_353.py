"""Tests for mixed_regret_design (§353 cutting plane, #2610)."""
from __future__ import annotations

from itertools import product
import pytest, torch
from torchoed.criteria.decision import mixed_regret_design


def test_section_353d_witness(monkeypatch):
    prior, utility = torch.tensor([0.5, 0.5], dtype=torch.float64), torch.eye(2, dtype=torch.float64)
    liks = [torch.tensor(m, dtype=torch.float64) for m in ([[0.5, 0.5], [0.0, 1.0]], [[5 / 6, 1 / 6], [1 / 6, 5 / 6]], [[1.0, 0.0], [0.5, 0.5]])]
    res = mixed_regret_design(prior, liks, utility, radius=0.5)
    assert float(res["lower"]) <= 1 / 18 + 1e-12 and float(res["upper"]) >= 1 / 18 - 1e-12 and float(res["upper"] - res["lower"]) <= 1e-9
    assert torch.allclose(res["weights"], torch.full((3,), 1 / 3, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(res["pure_regret"], torch.tensor([1 / 6, 1 / 12, 1 / 6], dtype=torch.float64), atol=1e-9)
    exp_w = torch.tensor([[0.0, 1 / 6, 1 / 6], [1 / 12, 0.0, 1 / 12], [1 / 6, 1 / 6, 0.0]], dtype=torch.float64)
    assert torch.allclose(res["pairwise"], exp_w, atol=1e-9)
    res1 = mixed_regret_design(prior, liks, utility, radius=0.5, max_iter=1)
    assert float(res1["lower"]) <= 1 / 18 + 1e-12 and float(res1["upper"]) >= 1 / 18 - 1e-12
    # A1 regression: non-optimal feasible witness pi=(0, 1) (regret 0) cannot supply U; open [L, U] brackets 1/18.
    import torchoed.criteria.decision as dec
    monkeypatch.setattr(dec, "_solve_lp", lambda c, G, b, *_: (torch.cat([torch.tensor([0.0, 1.0], dtype=c.dtype), c.new_zeros(c.numel() - 2)]), b.new_zeros(b.numel()), 1))
    res_bad = mixed_regret_design(prior, liks, utility, radius=0.5, max_iter=1)
    assert float(res_bad["lower"]) <= 1 / 18 <= float(res_bad["upper"]) and float(res_bad["upper"]) > 0.0


def _scipy_pairwise(prior, Pd, Pe, loss, radius, cd, ce, linprog):
    K, J, Yd, Ye = prior.shape[0], loss.shape[0], Pd.shape[1], Pe.shape[1]
    n_var, A_ub, b_ub = 2 * K + Yd, [], []
    for y in range(Yd):
        for j in range(J):
            row = [-(float(loss[j, k] * Pd[k, y])) for k in range(K)] + [0.0] * (Yd + K); row[K + y] = 1.0
            A_ub.append(row); b_ub.append(0.0)
    for k in range(K):
        r1, r2 = [0.0] * n_var, [0.0] * n_var
        r1[k], r1[K + Yd + k], r2[k], r2[K + Yd + k] = 1.0, -1.0, -1.0, -1.0
        A_ub += [r1, r2]; b_ub += [float(prior[k]), -float(prior[k])]
    A_ub.append([0.0] * (K + Yd) + [1.0] * K); b_ub.append(2.0 * radius)
    bounds = [(0.0, None)] * K + [(None, None)] * Yd + [(0.0, None)] * K
    best = -float("inf")
    for rho in product(range(J), repeat=Ye):
        a_e = (loss[list(rho), :] * Pe.T).sum(dim=0)
        sol = linprog([float(a_e[k]) for k in range(K)] + [-1.0] * Yd + [0.0] * K, A_ub=A_ub, b_ub=b_ub, A_eq=[[1.0] * K + [0.0] * (Yd + K)], b_eq=[1.0], bounds=bounds, method="highs")
        assert sol.success
        best = max(best, -float(sol.fun) + cd - ce)
    return best


def test_two_design_closed_form_vs_scipy():
    linprog = pytest.importorskip("scipy.optimize").linprog
    radii, costs = (0.2, 0.5, 1.0), (0.0, 0.05)
    for s in range(10):
        g = torch.Generator().manual_seed(36100 + s)
        loss = torch.randint(1, 10, (3, 3), generator=g, dtype=torch.float64); loss.fill_diagonal_(0.0)
        p_raw = torch.randint(1, 10, (3,), generator=g, dtype=torch.float64); prior = p_raw / p_raw.sum()
        liks = [(m := torch.randint(1, 10, (3, int(torch.randint(1, 4, (1,), generator=g).item())), generator=g, dtype=torch.float64)) / m.sum(dim=1, keepdim=True) for _ in range(2)]
        rad, c_vec = radii[s % 3], torch.tensor([costs[s % 2], costs[(s // 2) % 2]], dtype=torch.float64)
        a = _scipy_pairwise(prior, liks[0], liks[1], loss, rad, float(c_vec[0]), float(c_vec[1]), linprog)
        b = _scipy_pairwise(prior, liks[1], liks[0], loss, rad, float(c_vec[1]), float(c_vec[0]), linprog)
        res = mixed_regret_design(prior, liks, -loss, radius=rad, cost=c_vec)
        exp_u = 0.0 if (a <= 0.0 or b <= 0.0) else (a * b) / (a + b)
        exp_pure = 0.0 if (a <= 0.0 or b <= 0.0) else min(a, b)
        assert abs(float(res["upper"]) - exp_u) <= 1e-8 and abs(float(res["pure_regret"].min()) - exp_pure) <= 1e-8
        assert abs(float(res["pairwise"][0, 1]) - a) <= 1e-8 and abs(float(res["pairwise"][1, 0]) - b) <= 1e-8


def test_three_designs_vs_dense_grid():
    g = torch.Generator().manual_seed(36200)
    loss = torch.randint(1, 10, (3, 3), generator=g, dtype=torch.float64); loss.fill_diagonal_(0.0)
    prior = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64)
    liks = [(m := torch.randint(1, 10, (3, yd), generator=g, dtype=torch.float64)) / m.sum(dim=1, keepdim=True) for yd in (2, 3, 2)]
    res = mixed_regret_design(prior, liks, -loss, radius=0.4)
    assert float(res["lower"]) <= float(res["upper"]) and float(res["upper"] - res["lower"]) <= 1e-8
    assert float(res["upper"]) <= float(res["pure_regret"].min()) + 1e-12
    N = 400
    P_grid = torch.tensor([[i / N, j / N, (N - i - j) / N] for i in range(N + 1) for j in range(N + 1 - i)], dtype=torch.float64)
    P_grid = P_grid[0.5 * (P_grid - prior[None, :]).abs().sum(dim=1) <= 0.4 + 1e-12]
    fs = torch.stack([(loss[None, :, :, None] * P_grid[:, None, :, None] * L[None, None, :, :]).sum(dim=2).amin(dim=1).sum(dim=1) for L in liks], dim=1)
    g_grid = float(((fs @ res["weights"]) - fs.amin(dim=1)).max().item())
    assert 0.0 <= float(res["upper"]) - g_grid <= 1e-2


def test_mixed_regret_value_errors():
    p, u, L = torch.tensor([0.5, 0.5], dtype=torch.float64), torch.eye(2, dtype=torch.float64), torch.full((2, 2), 0.5, dtype=torch.float64)
    with pytest.raises(ValueError):
        mixed_regret_design(p, [L, torch.full((3, 2), 0.5, dtype=torch.float64)], u, radius=0.1)
    with pytest.raises(ValueError):
        mixed_regret_design(p, [L, L], u, radius=-0.1)
