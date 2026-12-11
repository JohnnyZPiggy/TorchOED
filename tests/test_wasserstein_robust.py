"""Tests for 1-Wasserstein distributionally robust D-optimal design (§212)."""
import math

import pytest
import torch

from torchoed.solvers.wasserstein import wasserstein_nature, wasserstein_robust_design


def _dual_grid_max(ell: torch.Tensor, pi: torch.Tensor, cost: torch.Tensor, eps: float, lam_ret: float) -> float:
    if math.isinf(eps):
        return float(ell.min().item())
    diff_c = cost[:, None, :] - cost[:, :, None]
    diff_ell = (ell[None, :, None] - ell[None, None, :]).expand_as(diff_c)
    pos = diff_c > 0
    ratios = diff_ell[pos] / diff_c[pos]
    pos_r = ratios[ratios >= 0]
    lam_max = max(10.0, 2.0 * max(lam_ret, float(pos_r.max().item()) if pos_r.numel() else 0.0))
    grid = torch.cat([torch.linspace(0.0, lam_max, 200_001, dtype=torch.float64), ell.new_tensor([lam_ret])])
    best = -math.inf
    for chunk in grid.split(10_000):
        vals = ell[None, None, :] + chunk[:, None, None] * cost[None, :, :]
        d = -chunk * eps + (pi[None, :] * vals.min(dim=-1).values).sum(dim=-1)
        best = max(best, float(d.max().item()))
    return best


def test_wasserstein_nature_hand_example():
    pi = torch.tensor([0.5, 0.5], dtype=torch.float64)
    ell = torch.tensor([0.0, -1.0], dtype=torch.float64)
    cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    res = wasserstein_nature(ell, pi, cost, 0.25)
    assert abs(res["value"] - (-0.75)) <= 1e-15
    assert torch.allclose(res["Q"], torch.tensor([0.25, 0.75], dtype=torch.float64), atol=1e-15, rtol=0.0)
    assert abs(res["transport_cost"] - 0.25) <= 1e-15


def test_wasserstein_nature_duality_sandwich():
    g = torch.Generator().manual_seed(212)
    for idx in range(20):
        S = 2 + (idx % 4)
        ell = torch.randn(S, generator=g, dtype=torch.float64)
        raw = torch.rand(S, generator=g, dtype=torch.float64)
        pi = raw / raw.sum()
        cost = torch.rand((S, S), generator=g, dtype=torch.float64)
        cost.fill_diagonal_(0.0)
        if idx % 3 == 0:
            cost[0, 1] = 0.0
        eps = math.inf if idx == 19 else (0.0 if idx == 18 else float(torch.rand(1, generator=g).item()))
        if idx == 18:
            cost = cost + 0.1 * (1.0 - torch.eye(S, dtype=torch.float64))
        res = wasserstein_nature(ell, pi, cost, eps)
        gamma, Q = res["gamma"], res["Q"]
        assert bool((gamma >= -1e-15).all())
        assert torch.allclose(gamma.sum(dim=1), pi, atol=1e-12, rtol=0.0)
        assert float((gamma * cost).sum().item()) <= eps + 1e-12
        assert abs(float((Q * ell).sum().item()) - res["value"]) <= 1e-12
        dual_max = _dual_grid_max(ell, pi, cost, eps, res["lam"])
        assert abs(res["value"] - dual_max) <= 1e-9
        if math.isinf(eps):
            assert abs(res["value"] - float(ell.min().item())) <= 1e-12
        if eps == 0.0:
            assert abs(res["value"] - float((pi * ell).sum().item())) <= 1e-12


def test_wasserstein_robust_design_exp_decay_oracle():
    b = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    x = torch.arange(51, dtype=torch.float64) / 10.0
    ex = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack([ex, -x[None, :] * ex], dim=-1)
    logdet_opt = torch.tensor([0.1353352832366127, 0.033833820809153176, 0.008458455202288294], dtype=torch.float64).log()
    pi = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
    cost = (b[:, None] - b[None, :]).abs()
    for eps, step, iters, tau_star in [(0.0, 0.05, 2000, -0.15451791025884336),
                                       (0.25, 0.005, 5000, -0.2173139365304256)]:
        res = wasserstein_robust_design(F, logdet_opt, pi, cost, eps, step=step, iters=iters)
        assert res["value"] <= tau_star + 1e-9 <= res["upper"]
        assert res["upper"] - res["value"] <= 1e-2
        assert res["Q_bar"].shape == (3,)
        assert abs(float(res["Q_bar"].sum().item()) - 1.0) <= 1e-12

    res_def = wasserstein_robust_design(F, logdet_opt, pi, cost, 0.25, iters=20)
    assert res_def["value"] <= res_def["upper"] + 1e-12


def test_wasserstein_boundary_validation():
    ell = torch.zeros(2, dtype=torch.float64)
    pi = torch.tensor([0.5, 0.5], dtype=torch.float64)
    cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError):
        wasserstein_nature(ell, torch.tensor([0.6, 0.6], dtype=torch.float64), cost, 0.1)
    with pytest.raises(ValueError):
        wasserstein_nature(ell, pi, torch.ones((2, 2), dtype=torch.float64), 0.1)
    with pytest.raises(ValueError):
        wasserstein_nature(ell, pi, cost, -0.1)
