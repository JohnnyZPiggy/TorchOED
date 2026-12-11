"""Tests for minimax-regret and relative-efficiency robust A/I designs (§210)."""

import pytest
import torch

from torchoed.solvers.regret import regret_robust_design


def test_section_210_oracle() -> None:
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    f_list = [torch.stack([torch.ones_like(x), x, x * x], dim=1), torch.stack([torch.ones_like(x), x], dim=1)]
    bounds = torch.tensor([[8.0, 8.0], [2.0, 2.0]], dtype=torch.float64)

    res_r = regret_robust_design(f_list, "A", objective="additive", opt_bounds=bounds)
    q_r = (3.0 + 2.0**0.5) / 7.0
    w_r = torch.tensor([q_r / 2.0, 0.0, 1.0 - q_r, 0.0, q_r / 2.0], dtype=torch.float64)
    torch.testing.assert_close(res_r["weights"], w_r, atol=1e-4, rtol=0.0)
    opt_r = 2.0 - 2.0**0.5
    assert float(res_r["lower"]) <= opt_r + 1e-12 and opt_r <= float(res_r["upper"]) + 1e-12
    assert float(res_r["upper"]) - float(res_r["lower"]) <= 1e-6
    assert res_r["reason"] == "converged"
    torch.testing.assert_close(res_r["lam"], torch.tensor([0.207106781187, 0.792893218813], dtype=torch.float64), atol=1e-3, rtol=0.0)

    res_e = regret_robust_design(f_list, "A", objective="relative", opt_bounds=bounds)
    q_e = 1.0 / (2.0**0.5)
    w_e = torch.tensor([q_e / 2.0, 0.0, 1.0 - q_e, 0.0, q_e / 2.0], dtype=torch.float64)
    torch.testing.assert_close(res_e["weights"], w_e, atol=1e-4, rtol=0.0)
    opt_e = 0.188226406460
    assert float(res_e["lower"]) <= opt_e + 1e-9 and opt_e <= float(res_e["upper"]) + 1e-9
    assert float(res_e["upper"]) - float(res_e["lower"]) <= 1e-6
    assert res_e["reason"] == "converged"
    eff_opt = 2.0 / (1.0 + 2.0**0.5)
    assert float(res_e["worst_efficiency_lower"]) <= eff_opt + 1e-12
    assert abs(float(res_e["worst_efficiency_lower"]) - eff_opt) <= 1e-5
    torch.testing.assert_close(res_e["lam"], torch.tensor([0.292893218813, 0.707106781187], dtype=torch.float64), atol=1e-3, rtol=0.0)


def test_independent_validity_random() -> None:
    gen = torch.Generator().manual_seed(210)
    for idx in range(10):
        crit = "A" if idx % 2 == 0 else "I"
        obj = "relative" if idx < 5 else "additive"
        f_list, b_list = [], []
        for _ in range(3):
            p = int(torch.randint(2, 4, (), generator=gen))
            f_list.append(torch.randn((6, p), generator=gen, dtype=torch.float64))
            raw = torch.randn((p, p), generator=gen, dtype=torch.float64)
            b_list.append(torch.eye(p, dtype=torch.float64) if crit == "A" else raw @ raw.T + 0.1 * torch.eye(p, dtype=torch.float64))

        res = regret_robust_design(f_list, crit, objective=obj, B=(b_list if crit == "I" else None), delta=1e-7, tol=1e-5, steps=5000)
        w, lam, ob = res["weights"], res["lam"], res["opt_bounds"]
        lb, ub, gap = float(res["lower"]), float(res["upper"]), float(res["gap"])
        assert lb <= ub + 1e-12

        # Dense independent evaluation over 2000 random Dirichlet weights
        u = -torch.log(torch.rand((2000, 6), generator=gen, dtype=torch.float64).clamp_min(1e-12))
        ws = u / u.sum(dim=1, keepdim=True)
        worst = torch.full((2000,), -float("inf"), dtype=torch.float64)
        for s in range(3):
            ms = torch.einsum("bi,ij,ik->bjk", ws, f_list[s], f_list[s])
            phis = torch.einsum("bjk,kj->b", torch.linalg.inv(ms), b_list[s])
            gs = (torch.log(phis) - torch.log(ob[s, 0])) if obj == "relative" else (phis - ob[s, 0])
            worst = torch.maximum(worst, gs)
        assert lb <= float(worst.min()) + 1e-10

        # §210 (a) optimality condition at returned (w, lam)
        lhs_vec = torch.zeros(6, dtype=torch.float64)
        rhs_val = 0.0
        for s in range(3):
            minv = torch.linalg.inv((f_list[s] * w[:, None]).T @ f_list[s])
            phi_s = float(torch.trace(b_list[s] @ minv))
            psi_s = ((f_list[s] @ minv) * (f_list[s] @ minv @ b_list[s])).sum(dim=1)
            c_s = (1.0 / phi_s) if obj == "relative" else 1.0
            lhs_vec = lhs_vec + float(lam[s]) * c_s * psi_s
            rhs_val += float(lam[s]) * c_s * phi_s
        assert float(lhs_vec.max()) - rhs_val <= gap + 1e-9


def test_validation_errors() -> None:
    f = [torch.randn((5, 2), dtype=torch.float64)]
    with pytest.raises(ValueError):
        regret_robust_design(f, "I")
    with pytest.raises(ValueError):
        regret_robust_design(f, "I", B=[torch.eye(3, dtype=torch.float64)])
    with pytest.raises(ValueError):
        regret_robust_design(f, "I", B=[torch.eye(2, dtype=torch.float32)])
    with pytest.raises(ValueError):
        regret_robust_design(f, "A", objective="relative", opt_bounds=torch.tensor([[0.0, 1.0]], dtype=torch.float64))
