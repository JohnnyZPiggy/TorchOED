"""Tests for certified maximin I ratio (§322, #2256)."""
from fractions import Fraction
import pytest, torch
from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_ratio_certified_i


def _exact_i_ratio(F, B, w, lam, local, bounds):
    C, S, T = 0.0, torch.zeros(F.shape[1], dtype=torch.float64), 0.0
    for k in range(F.shape[0]):
        Minv = torch.linalg.inv(F[k].mT @ (w[:, None] * F[k]))
        Ck = float(torch.trace(B[k] @ Minv))
        R = F[k] @ Minv
        ak, bk = float(local[k]), min(float(bounds[k]), 1.0)
        C += float(lam[k]) * Ck / ak
        S += float(lam[k]) * ((R @ B[k]) * R).sum(dim=-1) / ak
        T = max(T, Ck / (bk * ak))
    return min((C * C) / (float(S.max()) * T), 1.0)


def test_section_322_exact_case():
    F = torch.tensor([[[2.0], [1.0]], [[1.0], [2.0]]], dtype=torch.float64)
    B = torch.tensor([[[2.0]], [[3.0]]], dtype=torch.float64)
    w = torch.tensor([0.25, 0.75], dtype=torch.float64)
    lam = torch.tensor([0.5, 0.5], dtype=torch.float64)
    local = torch.tensor([0.5, 0.75], dtype=torch.float64)
    oracle = float(Fraction(14, 29))
    ratio = _maximin_ratio_certified_i(F, B, w, lam, local, torch.ones(2, dtype=torch.float64))
    assert oracle * (1.0 - 1e-9) <= ratio <= oracle


def test_random_soundness():
    gen = torch.Generator().manual_seed(2256)
    for idx in range(30):
        K, p = 2 + (idx % 2), 2 + ((idx // 2) % 2)
        cond_b = 1.0 if (idx // 4) % 2 == 0 else 1e2
        F = torch.randn(K, 300, p, generator=gen, dtype=torch.float64)
        B = torch.empty(K, p, p, dtype=torch.float64)
        for k in range(K):
            Q, _ = torch.linalg.qr(torch.randn(p, p, generator=gen, dtype=torch.float64))
            B[k] = Q @ torch.diag(torch.logspace(0, 0 if cond_b == 1.0 else 2, p, dtype=torch.float64)) @ Q.mT
        w = torch.rand(300, generator=gen, dtype=torch.float64); w = w / w.sum()
        lam = torch.rand(K, generator=gen, dtype=torch.float64); lam = lam / lam.sum()
        local = torch.tensor([float(torch.trace(B[k] @ torch.linalg.inv(F[k].mT @ (w[:, None] * F[k])))) * 0.9 for k in range(K)], dtype=torch.float64)
        bounds = torch.ones(K, dtype=torch.float64)
        exact = _exact_i_ratio(F, B, w, lam, local, bounds)
        cert = _maximin_ratio_certified_i(F, B, w, lam, local, bounds)
        assert exact * (1.0 - 1e-6) <= cert <= exact * (1.0 + 1e-12)


@pytest.mark.parametrize("bad", ("b_non_spd", "local_nonfinite"))
def test_fail_closed(bad):
    F = torch.tensor([[[2.0, 0.0], [0.0, 2.0]], [[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)
    B = torch.eye(2, dtype=torch.float64).repeat(2, 1, 1)
    w = lam = torch.tensor([0.5, 0.5], dtype=torch.float64)
    local = bounds = torch.tensor([1.0, 1.0], dtype=torch.float64)
    if bad == "b_non_spd":
        B[0] = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    else:
        local = torch.tensor([float("nan"), 1.0], dtype=torch.float64)
    assert _maximin_ratio_certified_i(F, B, w, lam, local, bounds) == 0.0


def test_maximin_design_i_end_to_end():
    t = torch.linspace(0.0, 1.0, 3000, dtype=torch.float64)
    bs = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    e = torch.exp(-bs[:, None] * t[None, :])
    F = torch.stack((e, -bs[:, None] * t[None, :] * e), dim=-1)
    B = (torch.eye(2, dtype=torch.float64) + torch.tensor([[0.5, 0.0], [0.0, 0.0]], dtype=torch.float64)).repeat(3, 1, 1)
    res = maximin_design(F, "I", B=B, method="interior")
    assert res["ratio_bound"] * (1.0 - 1e-6) <= res["ratio_bound_certified"] <= res["ratio_bound"] * (1.0 + 1e-12)
