"""Tests for §266 compound_e_design (P15 W90, #1836)."""

from __future__ import annotations

import math

import pytest
import torch

from torchoed.solvers.compound import compound_design, compound_e_design


def _quad1d() -> torch.Tensor:
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), dim=1)


def test_compound_e_oracle_266c() -> None:
    F = _quad1d()
    res = compound_e_design(F, (0.5, 0.0, 0.5))
    w_star = 0.24082344152962640957403670030710224
    expected_w = torch.tensor([w_star, 1.0 - 2.0 * w_star, w_star], dtype=torch.float64)
    assert torch.allclose(res["weights"], expected_w, atol=1e-6, rtol=0.0)
    assert abs(res["value"] - (-1.1733104512110676772017866809204314)) <= 1e-9
    assert res["gap"] <= 1e-8
    assert res["multiplicity"] == 1
    assert res["certified"] is True


def test_e_optimal_oracle() -> None:
    F = _quad1d()
    res = compound_e_design(F, (0.0, 0.0, 1.0))
    expected_w = torch.tensor([0.2, 0.6, 0.2], dtype=torch.float64)
    assert torch.allclose(res["weights"], expected_w, atol=1e-5, rtol=0.0)
    assert abs(res["objectives"][2] - math.log(0.2)) <= 1e-9
    assert res["gap"] <= 1e-6


def test_certificate_validity_independent_oracle() -> None:
    np = pytest.importorskip("numpy")
    scipy_opt = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(266)

    for inst in range(20):
        p = int(rng.choice([2, 3, 4]))
        if inst % 4 == 0:
            half_m = int(rng.integers(p, 7))
            H = rng.normal(size=(half_m, p))
            F_np = np.vstack([H, -H])
            # Break exact negation symmetry in first coordinate so F spans with symmetric pairs
            F_np[:, 0] = np.abs(F_np[:, 0]) + 0.5
        else:
            m = int(rng.integers(p + 1, 13))
            F_np = rng.normal(size=(m, p))
        m = F_np.shape[0]
        raw_lam = rng.dirichlet([1.0, 1.0, 1.5])
        lam = (float(raw_lam[0]), float(raw_lam[1]), float(max(raw_lam[2], 0.05)))
        s = sum(lam)
        lam = (lam[0] / s, lam[1] / s, lam[2] / s)

        def neg_obj(z: np.ndarray) -> float:
            xi, t = z[:m], z[m]
            if t <= 1e-12 or np.any(xi < -1e-12):
                return 1e12
            M = (F_np * xi[:, None]).T @ F_np
            M = 0.5 * (M + M.T)
            ev = np.linalg.eigvalsh(M)
            if ev[0] <= 1e-12:
                return 1e12
            ell_d = float(np.log(ev).mean())
            ell_a = float(-np.log(np.sum(1.0 / ev)))
            return -(lam[0] * ell_d + lam[1] * ell_a + lam[2] * math.log(t))

        def eig_con(z: np.ndarray) -> float:
            xi, t = z[:m], z[m]
            M = (F_np * xi[:, None]).T @ F_np
            return float(np.linalg.eigvalsh(0.5 * (M + M.T))[0] - t)

        best_ref = -float("inf")
        bounds = [(0.0, 1.0)] * m + [(1e-12, None)]
        cons = [
            {"type": "eq", "fun": lambda z: float(np.sum(z[:m]) - 1.0)},
            {"type": "ineq", "fun": eig_con},
        ]
        for st in range(5):
            xi0 = np.full(m, 1.0 / m) if st == 0 else rng.dirichlet(np.ones(m))
            M0 = (F_np * xi0[:, None]).T @ F_np
            t0 = max(float(np.linalg.eigvalsh(0.5 * (M0 + M0.T))[0]) * 0.9, 1e-8)
            z0 = np.concatenate([xi0, [t0]])
            opt = scipy_opt.minimize(neg_obj, z0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 200})
            if np.isfinite(opt.x).all() and np.clip(opt.x[:m], 0.0, None).sum() > 0.0:
                xi_opt = np.clip(opt.x[:m], 0.0, None)
                xi_opt /= xi_opt.sum()
                M_opt = (F_np * xi_opt[:, None]).T @ F_np
                ev = np.linalg.eigvalsh(0.5 * (M_opt + M_opt.T))
                if ev[0] > 1e-12:
                    val = lam[0] * float(np.log(ev).mean()) + lam[1] * float(-np.log(np.sum(1.0 / ev))) + lam[2] * math.log(float(ev[0]))
                    best_ref = max(best_ref, val)
        assert math.isfinite(best_ref)

        F_t = torch.from_numpy(F_np)
        for _ in range(5):
            xi_t = torch.from_numpy(rng.dirichlet(np.ones(m)))
            res = compound_e_design(F_t, lam, init=xi_t, max_iter=0)
            assert res["gap"] >= best_ref - res["value"] - 1e-9


def test_lambda_e_zero_consistency() -> None:
    gen = torch.Generator().manual_seed(2660)
    F = torch.randn(10, 3, generator=gen, dtype=torch.float64)
    res_e = compound_e_design(F, (0.6, 0.4, 0.0), tol=1e-11)
    res_c = compound_design(F, (0.6, 0.4, 0.0), tol=1e-11)
    val_c = 0.6 * float(res_c["objectives"][0].item()) + 0.4 * float(res_c["objectives"][1].item())
    assert abs(res_e["value"] - val_c) <= 1e-10


def test_double_min_eigenvalue_q_subproblem() -> None:
    F = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.9, 0.9]], dtype=torch.float64)
    init = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)
    res_opt = compound_e_design(F, (0.0, 0.0, 1.0), init=init, max_iter=0)
    res_id = compound_e_design(F, (0.0, 0.0, 1.0), init=init, max_iter=0, q_steps=0)
    assert res_opt["multiplicity"] == 2 and res_id["multiplicity"] == 2
    assert res_opt["gap"] <= 1e-12
    assert abs(res_id["gap"] - math.log(1.62)) <= 1e-12
