"""Tests for §324 certified lazy maximin I scan (#2275)."""

import math

import pytest
import torch

import torchoed.solvers.interior_point as ip
from torchoed import maximin_design
from torchoed.certificates.robust import _certified_b_metric, _certified_rho_i, _score_envelope


def _rand_spd(p: int, cond: float, gen: torch.Generator) -> torch.Tensor:
    Q, _ = torch.linalg.qr(torch.randn((p, p), dtype=torch.float64, generator=gen))
    ev = torch.logspace(0.0, math.log10(cond), p, dtype=torch.float64)
    A = Q @ torch.diag(ev) @ Q.T
    return 0.5 * (A + A.T)


def test_envelope_i_mpmath_oracle_324():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    g = torch.Generator().manual_seed(324)
    for m_cond, b_cond in ((1e1, 1.0), (1e4, 1e3), (1e7, 1e3)):
        M = _rand_spd(3, m_cond, g)
        B = _rand_spd(3, b_cond, g)
        H = torch.cholesky_inverse(torch.linalg.cholesky(M))
        H = 0.5 * (H + H.T)
        metric = _certified_b_metric(B)
        assert metric is not None
        l, h = _score_envelope(M.unsqueeze(0), H.unsqueeze(0), "I", metrics=[metric])
        assert float(l[0]) > 0.0
        X = torch.randn((20, 3), dtype=torch.float64, generator=g)
        R = X @ H
        x_hat = (R * (R @ B)).sum(1)
        Mm = mp.matrix([[mp.mpf(float(M[i, j])) for j in range(3)] for i in range(3)])
        Bm = mp.matrix([[mp.mpf(float(B[i, j])) for j in range(3)] for i in range(3)])
        Minv = Mm ** -1
        for i in range(20):
            fm = mp.matrix([[mp.mpf(float(X[i, j])) for j in range(3)]])
            r = fm * Minv
            x = (r * Bm * r.T)[0, 0]
            assert mp.mpf(float(l[0])) * x <= mp.mpf(float(x_hat[i])) <= mp.mpf(float(h[0])) * x


def test_rho_i_assignment_324():
    A = torch.tensor([[2.0]], dtype=torch.float64)
    N = torch.tensor([[1.0]], dtype=torch.float64)
    B = torch.tensor([[1.0]], dtype=torch.float64)
    rho = _certified_rho_i(M_prev=A, M=N, B=B, b=1.0, l=1.0)
    assert 4.0 <= rho <= 4.0 * (1.0 + 1e-6)


def test_envelope_i_fail_closed_324():
    M = torch.eye(2, dtype=torch.float64)
    H = torch.eye(2, dtype=torch.float64)
    l, h = _score_envelope(M.unsqueeze(0), H.unsqueeze(0), "I", metrics=[None])
    assert float(l[0]) == 0.0 and math.isinf(float(h[0])) and float(h[0]) > 0.0


def test_lazy_skip_fires_i_324(monkeypatch):
    x = torch.linspace(0.0, 1.0, 20_001, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, 3, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack((eb, -x[None, :] * eb), dim=-1)
    B = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64).expand(3, 2, 2).clone()
    monkeypatch.setattr(ip, "_LAZY_MIN_M", 10**9)
    ref = maximin_design(F, "I", B=B, method="interior", screen=True)
    monkeypatch.setattr(ip, "_LAZY_MIN_M", 0)
    laz = maximin_design(F, "I", B=B, method="interior", screen=True)
    assert laz["reason"] == "certified"
    assert min(laz["_lazy_evals"]) < F.shape[1]
    assert abs(float(laz["worst_efficiency_lower"]) - float(ref["worst_efficiency_lower"])) <= 1e-9
