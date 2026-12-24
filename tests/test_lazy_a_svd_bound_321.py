"""Tests for §321 certified SVD-residual bound on ||X_hat||_2 (#2255)."""

import math

import torch

from torchoed import approximate_design
from torchoed.solvers import frank_wolfe as fw


def _norm2_oracle(X: torch.Tensor) -> float:
    try:
        import mpmath as mp
        mp.mp.dps = 50
        p = X.shape[0]
        Xm = mp.matrix([[mp.mpf(float(X[i, j])) for j in range(p)] for i in range(p)])
        return float(mp.sqrt(max(mp.eigh(Xm.T * Xm)[0])))
    except ImportError:
        XtX = X.mT @ X
        v = torch.ones(X.shape[0], dtype=torch.float64)
        v = v / v.norm()
        for _ in range(200):
            v = XtX @ v
            v = v / v.norm()
        return float((v @ (XtX @ v)).sqrt()) * (1.0 - 1e-12)


def _near_id_cases():
    g = torch.Generator().manual_seed(3210)
    cases = []
    for p in (5, 10, 20):
        for delta in (1e-2, 1e-4, 1e-6):
            for _ in range(5):
                vecs = [torch.randn(p, generator=g, dtype=torch.float64) for _ in range(4)]
                a, b, c, d = (v / v.norm() for v in vecs)
                cases.append(torch.eye(p, dtype=torch.float64) + delta * (torch.outer(a, b) + torch.outer(c, d)))
    return cases


def _general_cases():
    g = torch.Generator().manual_seed(3211)
    cases = []
    for i in range(15):
        p = (5, 10, 20)[i % 3]
        U, _ = torch.linalg.qr(torch.randn(p, p, generator=g, dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn(p, p, generator=g, dtype=torch.float64))
        sv = torch.logspace(0, 8.0 * ((i + 1) / 15.0), p, dtype=torch.float64)
        cases.append(U @ torch.diag(sv) @ V.mT)
    return cases

def test_exact_check_321d():
    X = torch.diag(torch.tensor([5.0 / 4.0, 3.0 / 4.0], dtype=torch.float64))
    s_svd, s_max = fw._svd_norm_upper(X)
    assert s_max == 1.25 and 1.25 <= s_svd <= 1.25 * (1.0 + 1e-10)

def test_random_soundness_and_slack_321():
    for X in _near_id_cases():
        s_svd, _ = fw._svd_norm_upper(X)
        ref = _norm2_oracle(X)
        assert s_svd >= ref and s_svd / ref - 1.0 <= 1e-10
        eps_rho = fw._lazy_eps_rho(torch.eye(X.shape[0], dtype=torch.float64), X, X, 0.0)
        assert math.isfinite(eps_rho) and eps_rho <= 2e-11  # ω=1e-12 yields ~1.21e-11 even at I
    for X in _general_cases():
        assert fw._svd_norm_upper(X)[0] >= _norm2_oracle(X)

def test_lazy_a_end_to_end_321(monkeypatch):
    g = torch.Generator().manual_seed(3070)
    F = torch.randn(4_000, 5, generator=g, dtype=torch.float64)
    tol = 1e-6
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    ref = approximate_design(F, "A", method="pairwise", tol=tol)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    laz = approximate_design(F, "A", method="pairwise", tol=tol)
    assert ref["efficiency_bound"] >= 1.0 - tol and laz["efficiency_bound"] >= 1.0 - tol
    assert abs(laz["value"] - ref["value"]) / abs(ref["value"]) <= 1.1 * tol
