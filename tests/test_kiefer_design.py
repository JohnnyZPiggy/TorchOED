"""§188 and §191 oracle and monotonicity tests for kiefer_design."""
import math
import pytest
import torch

from torchoed import approximate_design, weighted_information
from torchoed.solvers.kiefer import _kiefer_line_derivatives, kiefer_design


def _quad5() -> torch.Tensor:
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    return torch.stack([torch.ones_like(x), x, x * x], dim=1)


def test_exact_first_iterate_191d():
    F = _quad5()
    res = kiefer_design(F, -2.0, rho=0.5, max_iter=1, tol=0.0, method="multiplicative")
    raw = torch.tensor([21297.0, 11934.0, 34513.0, 11934.0, 21297.0], dtype=torch.float64).sqrt()
    expected = raw / raw.sum()
    torch.testing.assert_close(res["weights"], expected, rtol=0.0, atol=1e-14)
    M1 = weighted_information(F, res["weights"])
    Minv = torch.linalg.inv(M1)
    S1 = float(torch.trace(Minv @ Minv))
    assert S1 < 2885.0 / 49.0


def test_a_oracle_188g():
    res = kiefer_design(_quad5(), -1.0, tol=1e-10)
    assert res["reason"] == "certified"
    expected = torch.tensor([0.25, 0.0, 0.5, 0.0, 0.25], dtype=torch.float64)
    torch.testing.assert_close(res["weights"], expected, rtol=0.0, atol=1e-4)
    assert math.isclose(res["value"], 3.0 / 8.0, rel_tol=1e-9)


def test_independent_a_optimum():
    F = torch.randn(30, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    ref_w = approximate_design(F, "A", tol=1e-12)["weights"]
    ref_val = 3.0 / float(torch.trace(torch.linalg.inv(weighted_information(F, ref_w))))
    res = kiefer_design(F, -1.0, tol=1e-10)
    assert math.isclose(res["value"], ref_val, rel_tol=1e-8)


@pytest.mark.parametrize("q", [-0.5, -2.0, -4.0])
def test_monotonicity_and_certificate(q):
    for seed in range(3):
        F = torch.randn(40, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        prev_S = float("inf")
        for t in range(51):
            res = kiefer_design(F, q, max_iter=t, tol=0.0, method="multiplicative")
            S = 4.0 * (res["value"] ** q)
            assert S <= prev_S * (1.0 + 1e-12)
            assert res["efficiency_bound"] <= 1.0 + 1e-12
            prev_S = S


def test_validation():
    F = _quad5()
    for q, rho in ((0.0, None), (0.5, None), (-2.0, 0.6), (-1.0, 1.0)):
        with pytest.raises(ValueError):
            kiefer_design(F, q, rho=rho, method="multiplicative")
    with pytest.raises(ValueError):
        kiefer_design(F, -1.0, method="foo")


def test_away_exact_first_step_and_optimum_200d():
    F = _quad5()
    r1 = kiefer_design(F, -2.0, method="away", max_iter=1, tol=0.0)
    t_star = 0.216989525982305835
    w0 = torch.full((5,), 0.2, dtype=torch.float64)
    e3 = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    torch.testing.assert_close(r1["weights"], w0 + t_star * (e3 - w0), rtol=0.0, atol=1e-12)
    Minv = torch.linalg.inv(weighted_information(F, r1["weights"]))
    assert math.isclose(float(torch.trace(Minv @ Minv)), 50.5103493395432544, rel_tol=1e-12)
    ro = kiefer_design(F, -2.0, method="away", tol=1e-12)
    assert ro["reason"] == "certified"
    alpha = 0.224259487182400446
    expected = torch.tensor([alpha, 0.0, 1.0 - 2.0 * alpha, 0.0, alpha], dtype=torch.float64)
    torch.testing.assert_close(ro["weights"], expected, rtol=0.0, atol=1e-8)
    assert math.isclose(ro["value"], 0.310187227437734546, rel_tol=1e-10)


def test_line_search_derivatives_oracle_200a():
    g = torch.Generator().manual_seed(17)
    eps = 1e-6
    for idx in range(30):
        p = 2 + (idx % 4)
        q = -0.5 if idx % 2 == 0 else -2.0
        toward = (idx % 3) != 0
        A = torch.randn((p, p), generator=g, dtype=torch.float64)
        M = A @ A.T + torch.eye(p, dtype=torch.float64)
        f = torch.randn((p,), generator=g, dtype=torch.float64)
        lam, U = torch.linalg.eigh(M)
        z = U.T @ f
        t_max = 0.8 if toward else 0.5 / float((f @ torch.linalg.solve(M, f)).item() + 1.0)
        t = (0.15 + 0.65 * float(torch.rand((), generator=g))) * t_max
        s, sp, spp = _kiefer_line_derivatives(lam, z, q, t, toward)
        dense_s = lambda tau: float(torch.linalg.eigvalsh((1.0 - tau) * M + tau * torch.outer(f, f) if toward else (1.0 + tau) * M - tau * torch.outer(f, f)).pow(q).sum())
        s_ref = dense_s(t)
        sp_ref = (dense_s(t + eps) - dense_s(t - eps)) / (2.0 * eps)
        eps2 = 1e-4
        spp_ref = (dense_s(t + eps2) - 2.0 * s_ref + dense_s(t - eps2)) / (eps2 * eps2)
        assert math.isclose(s, s_ref, rel_tol=1e-6)
        assert math.isclose(sp, sp_ref, rel_tol=1e-6)
        assert math.isclose(spp, spp_ref, rel_tol=1e-6)
        assert spp > 0.0


def test_away_crosscheck_and_speed_200():
    x = torch.linspace(-1.0, 1.0, 101, dtype=torch.float64)
    F = torch.stack([torch.ones_like(x), x, x * x], dim=1)
    ref_w = approximate_design(F, "A", method="away", tol=1e-10)["weights"]
    res_a = kiefer_design(F, -1.0, method="away", tol=1e-10)
    torch.testing.assert_close(res_a["weights"], ref_w, rtol=0.0, atol=1e-6)
    for q in (-0.5, -2.0):
        aw = kiefer_design(F, q, method="away", tol=1e-6)
        mu = kiefer_design(F, q, method="multiplicative", tol=1e-6)
        assert aw["reason"] == "certified" and aw["efficiency_bound"] >= 1.0 - 1e-6
        assert aw["iterations"] < mu["iterations"]


def test_default_away_certifies_k3_1975():
    x = torch.arange(401, dtype=torch.float64) / 400.0
    F = torch.stack([torch.ones_like(x), x, x * x], dim=1)
    res = kiefer_design(F, -2.0, tol=1e-8)
    assert res["reason"] == "certified" and res["efficiency_bound"] >= 1.0 - 1e-8
