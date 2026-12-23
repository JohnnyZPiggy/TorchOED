from fractions import Fraction
import math

import pytest
import torch

import torchoed.solvers.interior_point as ip
from torchoed import maximin_design
from torchoed.certificates.robust import _certified_rho, _score_envelope, _spd_test


def test_spd_test_311():
    z = torch.zeros((2, 2), dtype=torch.float64)
    assert _spd_test(torch.diag(torch.tensor([1.0, 1e-6], dtype=torch.float64)), z)
    c, s = math.cos(0.7), math.sin(0.7)
    Q = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    neg = Q @ torch.diag(torch.tensor([1.0, -1e-12], dtype=torch.float64)) @ Q.T
    assert not _spd_test(neg, z)
    assert not _spd_test(
        torch.diag(torch.tensor([1.0, 1e-14], dtype=torch.float64)),
        torch.full((2, 2), 1e-13, dtype=torch.float64),
    )


@pytest.mark.parametrize("p", [2, 5])
def test_certified_rho_diagonal_exact_311(p):
    K = 3
    a_vals = [[1.0 + 0.25 * ((k + i) % 4) for i in range(p)] for k in range(K)]
    b_vals = [[0.5 + 0.25 * ((2 * k + i) % 4) for i in range(p)] for k in range(K)]
    M = torch.stack([torch.diag(torch.tensor(r, dtype=torch.float64)) for r in a_vals])
    N = torch.stack([torch.diag(torch.tensor(r, dtype=torch.float64)) for r in b_vals])
    rho_d_exact = torch.tensor([max(a / b for a, b in zip(ar, br)) for ar, br in zip(a_vals, b_vals)], dtype=torch.float64)
    rho_a_exact = rho_d_exact.square()
    for crit, exact in (("D", rho_d_exact), ("A", rho_a_exact)):
        rho_bar = _certified_rho(M, N, crit)
        assert rho_bar is not None
        assert bool((rho_bar >= exact).all())
        assert bool((rho_bar <= exact * (1.0 + 1e-6)).all())


def test_certified_rho_random_oracle_311():
    g = torch.Generator().manual_seed(0)
    steps = (1e-6, 1e-3, 1e-1)
    for i in range(30):
        p = 2 if i % 2 == 0 else 4
        step = steps[i % len(steps)]
        A = torch.randn((p, p), dtype=torch.float64, generator=g)
        B = torch.randn((p, p), dtype=torch.float64, generator=g)
        M = (A @ A.T + 0.5 * torch.eye(p, dtype=torch.float64)).unsqueeze(0)
        N = M + step * (B @ B.T + 0.1 * torch.eye(p, dtype=torch.float64)).unsqueeze(0)
        Li = torch.linalg.inv(torch.linalg.cholesky(M[0]))
        rho_d_ref = 1.0 / float(torch.linalg.eigvalsh(Li @ N[0] @ Li.T)[0])
        rho_a_ref = float(torch.linalg.svdvals(torch.linalg.inv(N[0]) @ M[0])[0]) ** 2
        rho_d = _certified_rho(M, N, "D")
        rho_a = _certified_rho(M, N, "A")
        assert rho_d is not None and float(rho_d[0]) >= rho_d_ref * (1.0 - 1e-12)
        assert rho_a is not None and float(rho_a[0]) >= rho_a_ref * (1.0 - 1e-12)


def test_envelope_fraction_oracle_311():
    c, s = math.cos(0.4), math.sin(0.4)
    Q = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    M = Q @ torch.diag(torch.tensor([1.0, 1e-6], dtype=torch.float64)) @ Q.T
    H = torch.cholesky_inverse(torch.linalg.cholesky(M))
    Ms, Hs = M.unsqueeze(0), H.unsqueeze(0)
    l_d, h_d = _score_envelope(Ms, Hs, "D")
    l_a, h_a = _score_envelope(Ms, Hs, "A")
    assert float(l_d[0]) > 0.0 and float(l_a[0]) > 0.0
    g = torch.Generator().manual_seed(1)
    F = torch.randn((20, 2), dtype=torch.float64, generator=g)
    R = F @ H
    xd_hat = (F * R).sum(1)
    xa_hat = (R * R).sum(1)
    a, b, d = (Fraction(float(M[0, 0])), Fraction(float(M[0, 1])), Fraction(float(M[1, 1])))
    det = a * d - b * b
    inv = ((d / det, -b / det), (-b / det, a / det))
    for i in range(20):
        f0, f1 = Fraction(float(F[i, 0])), Fraction(float(F[i, 1]))
        r0 = inv[0][0] * f0 + inv[0][1] * f1
        r1 = inv[1][0] * f0 + inv[1][1] * f1
        xd = float(f0 * r0 + f1 * r1)
        xa = float(r0 * r0 + r1 * r1)
        assert float(l_d[0]) * xd <= float(xd_hat[i]) <= float(h_d[0]) * xd
        assert float(l_a[0]) * xa <= float(xa_hat[i]) <= float(h_a[0]) * xa


def test_lazy_skip_fires_d_311(monkeypatch):
    x = torch.linspace(0.0, 1.0, 20_001, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, 3, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack((eb, -x[None, :] * eb), dim=-1)
    monkeypatch.setattr(ip, "_LAZY_MIN_M", 0)
    sol = maximin_design(F, "D", method="interior", screen=True)
    assert sol["reason"] == "certified"
    assert min(sol["_lazy_evals"]) < F.shape[1]
