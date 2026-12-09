import math
import pytest
import torch
import torchoed as t


def test_kiefer_oracle_184e():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    w_a = torch.tensor([0.25, 0.0, 0.5, 0.0, 0.25], dtype=torch.float64)
    ra = t.kiefer_certificate(F, w_a, -1.0)
    assert math.isclose(ra["value"], 3.0 / 8.0, abs_tol=1e-14) and math.isclose(ra["S"], 8.0, abs_tol=1e-13)
    assert torch.allclose(ra["sensitivities"], torch.tensor([8.0, 4.25, 8.0, 4.25, 8.0], dtype=torch.float64), atol=1e-13)
    assert math.isclose(ra["efficiency_bound"], 1.0, abs_tol=1e-14) and math.isclose(ra["upper"], 3.0 / 8.0, abs_tol=1e-14)
    Mi = torch.linalg.inv(t.weighted_information(F, w_a))
    assert math.isclose(t.kiefer_certificate(F, w_a, -1.0, E=(3.0 / 64.0) * (Mi @ Mi))["upper"], 3.0 / 8.0, abs_tol=1e-14)
    w_d = torch.tensor([1.0 / 3.0, 0.0, 1.0 / 3.0, 0.0, 1.0 / 3.0], dtype=torch.float64)
    rd = t.kiefer_certificate(F, w_d, 0.0)
    assert math.isclose(rd["value"], (4.0 / 27.0) ** (1.0 / 3.0), abs_tol=1e-14) and math.isclose(rd["efficiency_bound"], 1.0, abs_tol=1e-14)
    assert torch.allclose(rd["sensitivities"], torch.tensor([3.0, 69.0 / 32.0, 3.0, 69.0 / 32.0, 3.0], dtype=torch.float64), atol=1e-13)


def test_kiefer_dense_and_autograd_oracle():
    g = torch.Generator().manual_seed(0)
    F = torch.randn(20, 3, generator=g, dtype=torch.float64)
    w = torch.softmax(torch.randn(20, generator=g, dtype=torch.float64), dim=0)
    Mi = torch.linalg.inv(F.T @ (w[:, None] * F))
    r1, r2, Mi2 = t.kiefer_certificate(F, w, -1.0), t.kiefer_certificate(F, w, -2.0), Mi @ Mi
    assert math.isclose(r1["value"], 3.0 / float(torch.trace(Mi)), rel_tol=1e-12)
    assert torch.allclose(r1["sensitivities"], ((F @ Mi2) * F).sum(dim=1), rtol=1e-12)
    assert math.isclose(r2["value"], (float(torch.trace(Mi2)) / 3.0) ** -0.5, rel_tol=1e-12)
    assert torch.allclose(r2["sensitivities"], ((F @ (Mi2 @ Mi)) * F).sum(dim=1), rtol=1e-12)
    for q in (0.0, -0.5, -1.0, -2.0):
        wv = w.clone().requires_grad_(True)
        lam = torch.linalg.eigvalsh(F.T @ (wv[:, None] * F))
        lp = lam.log().mean() if q == 0.0 else (1.0 / q) * ((lam**q).sum() / 3.0).log()
        res = t.kiefer_certificate(F, w, q)
        assert torch.allclose(torch.autograd.grad(lp, wv)[0], res["sensitivities"] / res["S"], rtol=1e-9)


def test_kiefer_weak_duality():
    g = torch.Generator().manual_seed(184)
    F = torch.randn(15, 3, generator=g, dtype=torch.float64)
    for _ in range(10):
        w = torch.softmax(torch.randn(15, generator=g, dtype=torch.float64), dim=0)
        wp = torch.softmax(torch.randn(15, generator=g, dtype=torch.float64), dim=0)
        for q in (0.0, -0.5, -2.0):
            rw, rwp = t.kiefer_certificate(F, w, q), t.kiefer_certificate(F, wp, q)
            assert rw["value"] <= t.kiefer_certificate(F, w, q, E=rwp["dual"])["upper"] + 1e-12
            assert rw["efficiency_bound"] <= 1.0 + 1e-12


def test_kiefer_validation():
    F = torch.randn(5, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with pytest.raises(ValueError):
        t.kiefer_certificate(F, torch.full((5,), 0.2, dtype=torch.float64), 0.5)
    with pytest.raises(ValueError):
        t.kiefer_certificate(F, torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0], dtype=torch.float64), -1.0)
