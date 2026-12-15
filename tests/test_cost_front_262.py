"""Tests for §262 cost-information front bound (`cost_front_bound`)."""

import math
import torch

from torchoed.solvers.compound import cost_constrained_d_design, cost_front_bound


def test_oracle_262_d_closed_form():
    budgets = torch.tensor([6.0 / 5.0, 3.0 / 2.0, 5.0 / 3.0], dtype=torch.float64)
    values = torch.tensor([math.log((b - 1.0) ** 2 * (2.0 - b)) / 3.0 for b in budgets.tolist()], dtype=torch.float64)
    slopes = torch.tensor([35.0 / 12.0, 2.0 / 3.0, 0.0], dtype=torch.float64)
    certs = torch.zeros(3, dtype=torch.float64)
    out = cost_front_bound(budgets, values, slopes, certs)
    ref_gaps = torch.tensor([0.1584683392910415633458879, 0.02776732956112866656891453], dtype=torch.float64)
    torch.testing.assert_close(out["interval_gaps"], ref_gaps, rtol=0.0, atol=1e-12)
    assert abs(out["gap"] - float(ref_gaps[0])) <= 1e-12
    assert abs(out["next_budget"] - 1.35) <= 1e-15


def test_oracle_262_d_from_solver():
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    costs = torch.tensor([2.0, 1.0, 2.0], dtype=torch.float64)
    budgets = torch.tensor([6.0 / 5.0, 3.0 / 2.0, 5.0 / 3.0], dtype=torch.float64)
    ref_v = [math.log((b - 1.0) ** 2 * (2.0 - b)) / 3.0 for b in budgets.tolist()]
    ref_nu = [35.0 / 12.0, 2.0 / 3.0, 0.0]
    vals, slopes, certs = [], [], []
    for b, vr, nr in zip(budgets.tolist(), ref_v, ref_nu):
        res = cost_constrained_d_design(F, costs, b, tol=1e-12, max_iter=50_000)
        assert abs(res["objective"] - vr) <= 1e-8
        assert abs(res["nu"] - nr) <= 1e-8
        vals.append(res["objective"]); slopes.append(res["nu"]); certs.append(res["gap"])
    out = cost_front_bound(budgets, torch.tensor(vals, dtype=torch.float64),
                           torch.tensor(slopes, dtype=torch.float64), torch.tensor(certs, dtype=torch.float64))
    ref_gaps = torch.tensor([0.1584683392910415633458879, 0.02776732956112866656891453], dtype=torch.float64)
    torch.testing.assert_close(out["interval_gaps"], ref_gaps, rtol=0.0, atol=1e-6)
    assert abs(out["next_budget"] - 1.35) <= 1e-15


def test_inexact_sandwich_random_instance():
    gen = torch.Generator().manual_seed(2620)
    F = torch.randn(8, 3, generator=gen, dtype=torch.float64)
    costs = 0.5 + 2.5 * torch.rand(8, generator=gen, dtype=torch.float64)
    b_lo, b_hi = float(costs.min().item()) + 0.15, float(costs.max().item()) - 0.1
    knots = torch.linspace(b_lo, b_hi, 5, dtype=torch.float64)
    vals, slopes, certs = [], [], []
    for b in knots.tolist():
        res = cost_constrained_d_design(F, costs, b, tol=5e-2, max_iter=5000)
        vals.append(res["objective"]); slopes.append(res["nu"]); certs.append(res["gap"])
    vals_t = torch.tensor(vals, dtype=torch.float64)
    slopes_t = torch.tensor(slopes, dtype=torch.float64)
    certs_t = torch.tensor(certs, dtype=torch.float64)
    intercepts = vals_t + certs_t - slopes_t * knots
    grid = torch.linspace(b_lo + 1e-3, b_hi - 1e-3, 50, dtype=torch.float64)
    for b in grid.tolist():
        v_ref = cost_constrained_d_design(F, costs, b, tol=1e-12, max_iter=50_000)["objective"]
        j = int(torch.searchsorted(knots, torch.tensor(b, dtype=torch.float64)).item()) - 1
        j = max(0, min(j, len(knots) - 2))
        l0 = float((vals_t[j] + (vals_t[j + 1] - vals_t[j]) * ((b - knots[j]) / (knots[j + 1] - knots[j]))).item())
        u = float((intercepts + slopes_t * b).min().item())
        assert l0 - 1e-9 <= v_ref <= u + 1e-9
