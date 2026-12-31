"""Tests for reorthogonalised Lanczos intersected with §356(b) in sensor_logdet_bounds (#2643)."""
from __future__ import annotations

import math
import pytest
import torch

from torchoed.solvers.sensor import _lanczos_logdet_quad_counts, sensor_logdet_bounds


def _rank8_base():
    g = torch.Generator().manual_seed(2643)
    Q, _ = torch.linalg.qr(torch.randn(50, 8, generator=g, dtype=torch.float64))
    spec = torch.linspace(1.0, 10.0, 8, dtype=torch.float64)
    U = Q * spec.sqrt().unsqueeze(0)
    w = torch.ones(8, dtype=torch.float64)
    return U, w, 1.0


def test_default_bit_identity():
    g = torch.Generator().manual_seed(17)
    U = torch.randn(16, 10, generator=g, dtype=torch.float64)
    w = torch.full((10,), 0.4, dtype=torch.float64)
    Z = torch.randint(0, 2, (16, 8), generator=torch.Generator().manual_seed(19), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
    Lam = float((w * U.square().sum(dim=0)).sum())
    for qt in (None, 1e-4):
        lo0, hi0, mv0, rx0 = _lanczos_logdet_quad_counts(U, w, 1.0, Z, 10, Lam, quad_tol=qt)
        lo1, hi1, mv1, rx1 = _lanczos_logdet_quad_counts(U, w, 1.0, Z, 10, Lam, quad_tol=qt, reorth=False)
        assert torch.equal(lo0, lo1) and torch.equal(hi0, hi1) and mv0 == mv1 and rx0 == rx1 == 0
        r0 = sensor_logdet_bounds(U, w, probes=16, lanczos_steps=10, quad_tol=qt, generator=torch.Generator().manual_seed(23))
        r1 = sensor_logdet_bounds(U, w, probes=16, lanczos_steps=10, quad_tol=qt, generator=torch.Generator().manual_seed(23), reorth=False)
        assert r0 == r1 and r0["radau_excluded"] == 0


def test_rank_deficient_containment_and_no_inversion():
    U, w, sigma = _rank8_base()
    inv_s2 = 1.0 / (sigma * sigma)
    H = inv_s2 * (U @ U.T)
    ev, V = torch.linalg.eigh(H)
    logdet_true = float(torch.log1p(ev.clamp_min(0.0)).sum().item())
    Z = torch.randint(0, 2, (50, 32), generator=torch.Generator().manual_seed(33700), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
    truth = ((V.T @ Z).square() * torch.log1p(ev.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
    Lam = float(inv_s2 * (w * U.square().sum(dim=0)).sum())
    lo, hi, mv, _ = _lanczos_logdet_quad_counts(U, w, inv_s2, Z, 50, Lam, quad_tol=1e-4, reorth=True)
    assert mv > 0
    for a, b, t in zip(lo.tolist(), hi.tolist(), truth.tolist()):
        tol = 1e-9 * max(1.0, abs(t))
        assert a <= b
        assert a - tol <= t <= b + tol
    for seed in (101, 202, 303):
        res = sensor_logdet_bounds(U, w, sigma=sigma, probes=256, lanczos_steps=50, quad_tol=1e-4, eta=0.25,
                                   generator=torch.Generator().manual_seed(seed), reorth=True)
        assert res["lower"] <= logdet_true <= res["upper"]


def test_sec356a_witness():
    b = 1.0 / 50.0
    U = torch.full((2, 1), math.sqrt(b), dtype=torch.float64)
    w = torch.ones(1, dtype=torch.float64)
    Z = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    X = torch.tensor([[1.0 + b, b], [b, 1.0 + b]], dtype=torch.float64)
    ev, V = torch.linalg.eigh(X)
    tau = float((V[0].square() * ev.log()).sum().item())
    lo, hi, mv, _ = _lanczos_logdet_quad_counts(U, w, 1.0, Z, 1, 2.0 * b, quad_tol=1e-6, reorth=True)
    assert mv == 1 and float(lo[0]) - 1e-12 <= tau <= float(hi[0]) + 1e-12
    gauss_val = math.log1p(b)
    expected_gap = 0.5 * math.log1p((b * b) / (1.0 + 2.0 * b))
    assert abs((gauss_val - tau) - expected_gap) <= 1e-12


def test_reorth_requires_quad_tol():
    U = torch.eye(4, dtype=torch.float64)
    w = torch.ones(4, dtype=torch.float64)
    with pytest.raises(ValueError, match="reorth=True"):
        sensor_logdet_bounds(U, w, probes=8, quad_tol=None, reorth=True)
