"""Tests for §260 front tolerance (`front_bound`) and cost-constrained D design."""

import math
import pytest
import torch

from torchoed.solvers.compound import compound_design, cost_constrained_d_design, front_bound


def _quad1d() -> torch.Tensor:
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), dim=1)


def test_front_oracle_260_c():
    ws = [1.0 / 4.0, 5.0 / 18.0, 1.0 / 3.0]
    y = torch.tensor([[math.log(4.0 * w * w * (1.0 - 2.0 * w)) / 3.0, math.log(w * (1.0 - 2.0 * w))] for w in ws], dtype=torch.float64)
    lams = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    ref = 0.0156072680526824936611790654737
    assert abs(front_bound(y, lams, torch.zeros(3, dtype=torch.float64))["delta"] - ref) <= 1e-12
    F = _quad1d()
    sols = [compound_design(F, (float(lam), 1.0 - float(lam), 0.0), tol=1e-12) for lam in lams.tolist()]
    assert abs(front_bound(torch.stack([s["objectives"][:2] for s in sols]), lams, torch.tensor([s["gap"] for s in sols], dtype=torch.float64))["delta"] - ref) <= 1e-8


def test_front_bound_independent_lp_oracle():
    np, linprog = pytest.importorskip("numpy"), pytest.importorskip("scipy.optimize").linprog
    lams = torch.tensor([0.0, 0.25, 0.5, 1.0], dtype=torch.float64)
    for seed in range(5):
        gen = torch.Generator().manual_seed(2600 + seed)
        m, p = int(torch.randint(6, 11, (1,), generator=gen).item()), 2 if seed % 2 == 0 else 3
        F = torch.randn(m, p, generator=gen, dtype=torch.float64)
        sols = [compound_design(F, (float(lam), 1.0 - float(lam), 0.0), tol=1e-12, max_iter=20 if seed % 2 == 0 else 2000) for lam in lams.tolist()]
        y, g = torch.stack([s["objectives"][:2] for s in sols]), torch.tensor([s["gap"] for s in sols], dtype=torch.float64)
        delta, Y = front_bound(y, lams, g)["delta"], y.numpy()
        for _ in range(20):
            xi = torch.rand(m, generator=gen, dtype=torch.float64); xi = xi / xi.sum()
            L = torch.linalg.cholesky(0.5 * ((M := (F * xi[:, None]).T @ F) + M.T))
            ld, la = float(2.0 * L.diagonal().log().sum().item() / p), float(-torch.cholesky_inverse(L).diagonal().sum().log().item())
            lp = linprog([0.0] * 4 + [1.0], A_ub=np.column_stack((-Y.T, -np.ones(2))), b_ub=np.array([-ld, -la]),
                         A_eq=np.array([[1.0] * 4 + [0.0]]), b_eq=[1.0], bounds=[(0.0, 1.0)] * 4 + [(0.0, None)], method="highs")
            assert lp.success and float(lp.fun) <= delta + 1e-9


def test_cost_oracle_260_c():
    F, costs = _quad1d(), torch.tensor([2.0, 1.0, 2.0], dtype=torch.float64)
    res = cost_constrained_d_design(F, costs, 1.5, tol=1e-10)
    torch.testing.assert_close(res["weights"], torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64), rtol=0, atol=1e-6)
    assert abs(res["objective"] + math.log(2.0)) <= 1e-9 and abs(res["nu"] - 2.0 / 3.0) <= 1e-4 and res["gap"] <= 1e-8 and res["cost"] <= 1.5 + 1e-12
    res_nb = cost_constrained_d_design(F, costs, 2.0, tol=1e-10)
    torch.testing.assert_close(res_nb["weights"], torch.full((3,), 1.0 / 3.0, dtype=torch.float64), rtol=0, atol=1e-6)
    assert abs(res_nb["nu"]) <= 1e-9


def test_cost_certificate_vs_slsqp():
    np, minimize = pytest.importorskip("numpy"), pytest.importorskip("scipy.optimize").minimize
    for seed in range(5):
        gen = torch.Generator().manual_seed(2610 + seed)
        m, p = int(torch.randint(6, 11, (1,), generator=gen).item()), 2 if seed % 2 == 0 else 3
        F, costs = torch.randn(m, p, generator=gen, dtype=torch.float64), 0.5 + 2.5 * torch.rand(m, generator=gen, dtype=torch.float64)
        c_min = float(costs.min().item())
        budget = c_min + 0.5 * (float((costs * compound_design(F, (1.0, 0.0, 0.0), tol=1e-10)["weights"]).sum().item()) - c_min)
        res = cost_constrained_d_design(F, costs, budget, tol=1e-9)
        assert res["cost"] <= budget + 1e-12
        Fn, cn = F.numpy(), costs.numpy()
        neg_ld = lambda w: -np.linalg.slogdet((Fn.T * w) @ Fn)[1] / p if np.linalg.slogdet((Fn.T * w) @ Fn)[0] > 0 else 1e6
        opt = -float(minimize(neg_ld, res["weights"].numpy(), method="SLSQP", bounds=[(0.0, 1.0)] * m,
                              constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}, {"type": "ineq", "fun": lambda w: budget - float(cn @ w)}],
                              options={"ftol": 1e-12, "maxiter": 500}).fun)
        assert res["objective"] >= opt - res["gap"] - 1e-9
        for _ in range(5):
            xi = torch.rand(m, generator=gen, dtype=torch.float64); xi = xi / xi.sum()
            if (cx := float((costs * xi).sum().item())) > budget:
                t = min((cx - budget) / (cx - c_min) + 1e-3, 0.99); xi = (1.0 - t) * xi; xi[int(costs.argmin().item())] += t
            wn = xi.numpy(); M = (Fn.T * wn) @ Fn
            dn, ld = np.sum((Fn @ np.linalg.inv(M)) * Fn, axis=1) / p, float(np.linalg.slogdet(M)[1] / p)
            for nu in (0.0, 0.5, 2.0):
                assert float(np.max(dn - nu * cn) - 1.0 + nu * budget) >= opt - ld - 1e-9
