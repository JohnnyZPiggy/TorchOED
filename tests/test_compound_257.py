"""Tests for §257 weighted-compound and epsilon-constraint D/A/I designs (#1787)."""

import math
import pytest
import torch

from torchoed.solvers.compound import compound_design, epsilon_constraint_design


def _quad_F() -> torch.Tensor:
    xs = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    return torch.stack((torch.ones_like(xs), xs, xs * xs), dim=1)


def test_compound_257d_oracle():
    F = _quad_F()
    r = compound_design(F, (0.5, 0.5, 0.0))
    assert torch.allclose(r["weights"], torch.tensor([5 / 18, 4 / 9, 5 / 18], dtype=torch.float64), atol=1e-8)
    M = r["information"]
    assert abs((float(torch.linalg.det(M)) / (4.0 / 27.0)) ** (1.0 / 3.0) - (25.0 / 27.0) ** (1.0 / 3.0)) <= 1e-8
    assert abs(8.0 / float(torch.linalg.inv(M).trace()) - 80.0 / 81.0) <= 1e-8
    assert r["certified"]
    assert torch.allclose(compound_design(F, (1.0, 0.0, 0.0))["weights"], torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=1e-8)
    assert torch.allclose(compound_design(F, (0.0, 1.0, 0.0))["weights"], torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64), atol=1e-8)


def test_epsilon_constraint_257d_oracle():
    F = _quad_F()
    r96 = epsilon_constraint_design(F, 0.96)
    assert torch.allclose(r96["weights"], torch.tensor([0.3, 0.4, 0.3], dtype=torch.float64), atol=1e-6)
    assert abs(r96["mu"] - 1.0 / 3.0) <= 1e-5
    assert r96["efficiency_A"] >= 0.96 - 1e-12 and r96["gap"] <= 1e-6

    r85 = epsilon_constraint_design(F, 0.85)
    assert r85["mu"] == 0.0
    assert torch.allclose(r85["weights"], torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=1e-8)

    r999 = epsilon_constraint_design(F, 0.999)
    w_exp = (8.0 + math.sqrt(0.064)) / 32.0
    assert torch.allclose(r999["weights"], torch.tensor([w_exp, 1.0 - 2.0 * w_exp, w_exp], dtype=torch.float64), atol=1e-6)
    assert abs(r999["mu"] - 4.7704627669472988867) / 4.7704627669472988867 <= 1e-4
    with pytest.raises(ValueError):
        epsilon_constraint_design(F, 1.0)


def test_compound_certificate_independent_oracle():
    np = pytest.importorskip("numpy")
    scipy_opt = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(257)
    for _ in range(5):
        m, p = int(rng.integers(6, 13)), int(rng.integers(2, 5))
        F_np, A_np = rng.standard_normal((m, p)), rng.standard_normal((p, p))
        W_np, lam = A_np @ A_np.T + 0.1 * np.eye(p), rng.dirichlet(np.ones(3))
        res = compound_design(torch.from_numpy(F_np), tuple(float(v) for v in lam), W=torch.from_numpy(W_np))
        xi_ret = res["weights"].numpy()

        def phi_np(xi):
            M = (F_np * xi[:, None]).T @ F_np
            sign, ld = np.linalg.slogdet(M)
            if sign <= 0:
                return -1e30
            Minv = np.linalg.inv(M)
            return lam[0] * (ld / p) - lam[1] * np.log(np.trace(Minv)) - lam[2] * np.log(np.trace(W_np @ Minv))

        opt = scipy_opt.minimize(lambda x: -phi_np(x), xi_ret, method="SLSQP", bounds=[(0.0, 1.0)] * m,
                                 constraints={"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
                                 options={"ftol": 1e-13, "maxiter": 500})
        phi_star = max(-float(opt.fun), phi_np(xi_ret))
        assert phi_np(xi_ret) >= phi_star - 1e-8
        for _ in range(5):
            xi = rng.dirichlet(np.ones(m))
            M = (F_np * xi[:, None]).T @ F_np
            Minv = np.linalg.inv(M)
            FM = F_np @ Minv
            psi = (lam[0] * np.sum(FM * F_np, axis=1) / p + lam[1] * np.sum(FM * FM, axis=1) / np.trace(Minv)
                   + lam[2] * np.sum((FM @ W_np) * FM, axis=1) / np.trace(W_np @ Minv))
            assert math.log(float(np.max(psi))) >= phi_star - phi_np(xi) - 1e-9
