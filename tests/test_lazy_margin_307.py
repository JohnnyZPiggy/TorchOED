"""Tests for §307 float64 error margins in the §304 lazy A scan (#2147)."""

import math

import pytest
import torch

from torchoed import approximate_design
from torchoed.solvers import frank_wolfe as fw


def _make_gaussian(m: int = 4_000, p: int = 5, seed: int = 3070) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, p, generator=g, dtype=torch.float64)


def _make_poly(deg: int, m: int = 1_000) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.3, m, dtype=torch.float64)
    return torch.stack([x**k for k in range(deg + 1)], dim=1)


def test_hand_check_307():
    N = torch.diag(torch.tensor([2.0, 1.0], dtype=torch.float64))
    Lc = torch.linalg.cholesky(N)
    M_prev = torch.eye(2, dtype=torch.float64)
    X = torch.linalg.solve(N, M_prev)
    B = torch.cholesky_inverse(Lc)
    e = float(torch.linalg.matrix_norm(M_prev - B @ N, ord="fro"))
    H = float(torch.linalg.matrix_norm(B, ord="fro")) / (1.0 - e)
    eps_a = fw._lazy_eps_a(N, Lc)
    eps_rho, _ = fw._lazy_eps_rho(N, M_prev, X, H)
    assert math.isfinite(eps_a) and eps_a <= 2e-14
    assert math.isfinite(eps_rho) and eps_rho <= 1e-14


def test_interval_oracle_mpmath():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    g = torch.Generator().manual_seed(3071)
    checked = 0
    for p in (2, 5, 10):
        for cond in (1e1, 1e4, 1e8):
            for _ in range(3):
                Q, _ = torch.linalg.qr(torch.randn(p, p, generator=g, dtype=torch.float64))
                ev = torch.logspace(0, math.log10(cond), p, dtype=torch.float64)
                N = Q @ torch.diag(ev) @ Q.mT
                N = 0.5 * (N + N.mT)
                Lc = torch.linalg.cholesky(N)
                eps_a = fw._lazy_eps_a(N, Lc)
                f = torch.randn(p, generator=g, dtype=torch.float64)
                a_hat = float(torch.linalg.solve(N, f).square().sum())
                Nm = mp.matrix([[mp.mpf(float(N[i, j])) for j in range(p)] for i in range(p)])
                fm = mp.matrix([mp.mpf(float(f[i])) for i in range(p)])
                xm = mp.lu_solve(Nm, fm)
                a_true = sum(v * v for v in xm)
                assert math.isfinite(eps_a)
                assert abs(mp.mpf(a_hat) - a_true) <= mp.mpf(eps_a) * a_true
                checked += 1
    assert checked == 27


@pytest.mark.parametrize(
    "name,F,tol",
    [
        ("gaussian", _make_gaussian(4_000, 5, 3070), 1e-6),
        ("poly4", _make_poly(4, 500), 1e-4),
        ("poly9", _make_poly(9, 500), 1e-4),
    ],
)
def test_lazy_margin_end_to_end(name, F, tol, monkeypatch):
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    ref = approximate_design(F, "A", method="pairwise", tol=tol)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    laz = approximate_design(F, "A", method="pairwise", tol=tol)
    assert ref["efficiency_bound"] >= 1.0 - tol
    assert laz["efficiency_bound"] >= 1.0 - tol
    assert abs(laz["value"] - ref["value"]) / abs(ref["value"]) <= 1.1 * tol


def test_lazy_margin_selection_identity(monkeypatch):
    F = _make_gaussian(4_000, 5, 3070)
    orig = fw._lazy_a_scan
    calls = 0

    def spy(F_, L, V, support, keys, R_scale, M_prev, M, state=None):
        nonlocal calls
        calls += 1
        W = torch.linalg.solve_triangular(L.mT, F_, upper=True, left=False)
        s = (W @ V).square().sum(1)
        a_ref = int(s.argmax())
        b_ref = int(support[s[support].argmin()])
        res = orig(F_, L, V, support, keys, R_scale, M_prev, M, state)
        assert (res[0], res[1]) == (a_ref, b_ref)
        return res

    monkeypatch.setattr(fw, "_lazy_a_scan", spy)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    out = approximate_design(F, "A", method="pairwise", tol=1e-6)
    assert out["efficiency_bound"] >= 1.0 - 1e-6
    assert calls > 0
