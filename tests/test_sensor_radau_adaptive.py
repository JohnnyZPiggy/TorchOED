"""Tests for §337 per-probe adaptive Radau stopping and singular-Jacobi fix in sensor_logdet_bounds (#2542)."""
from __future__ import annotations

import math

import pytest
import torch

from torchoed.solvers.sensor import sensor_logdet_bounds


def test_t1_exact_radau_oracles() -> None:
    U = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, math.sqrt(3.0)]], dtype=torch.float64)
    w = torch.ones(2, dtype=torch.float64)
    rl1 = (8.0 / 5.0) * math.log(7.0 / 2.0)
    ru1 = (7.0 / 13.0) * math.log(5.0) + (32.0 / 13.0) * math.log(7.0 / 4.0)
    g1 = 3.0 * math.log(7.0 / 3.0)
    truth = math.log(8.0)

    r_i = sensor_logdet_bounds(U, w, sigma=1.0, probes=4, lanczos_steps=5, quad_tol=0.1, generator=torch.Generator().manual_seed(1))
    assert r_i["quad_lower"] == pytest.approx(rl1, abs=1e-12)
    assert r_i["quad_upper"] == pytest.approx(ru1, abs=1e-12)
    assert r_i["lanczos_matvecs"] == 4

    r_ii = sensor_logdet_bounds(U, w, sigma=1.0, probes=4, lanczos_steps=5, quad_tol=0.01, generator=torch.Generator().manual_seed(2))
    assert r_ii["quad_lower"] == pytest.approx(truth, abs=1e-12)
    assert r_ii["quad_upper"] == pytest.approx(2.0964443147986507, abs=1e-12)
    assert r_ii["lanczos_matvecs"] == 8

    r_iip = sensor_logdet_bounds(U, w, sigma=1.0, probes=4, lanczos_steps=5, quad_tol=0.005, generator=torch.Generator().manual_seed(3))
    assert r_iip["quad_lower"] == pytest.approx(truth, abs=1e-12)
    assert r_iip["quad_upper"] == pytest.approx(truth, abs=1e-12)
    assert r_iip["lanczos_matvecs"] == 12

    r_iii = sensor_logdet_bounds(U, w, sigma=1.0, probes=4, lanczos_steps=1, quad_tol=None, generator=torch.Generator().manual_seed(4))
    assert r_iii["quad_lower"] == pytest.approx(rl1, abs=1e-12)
    assert r_iii["quad_upper"] == pytest.approx(g1, abs=1e-12)
    assert r_iii["lanczos_matvecs"] == 4

    for bad in (0.0, -1e-3, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="quad_tol"):
            sensor_logdet_bounds(U, w, probes=4, quad_tol=bad)  # type: ignore[arg-type]


def test_t2_containment_vs_dense() -> None:
    U = torch.randn((30, 12), generator=torch.Generator().manual_seed(2540), dtype=torch.float64)
    w = torch.full((12,), 0.5, dtype=torch.float64)
    res = sensor_logdet_bounds(U, w, sigma=0.3, probes=64, lanczos_steps=30, quad_tol=1e-6, generator=torch.Generator().manual_seed(7))
    Z = torch.randint(0, 2, (30, 64), generator=torch.Generator().manual_seed(7), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
    H = (1.0 / (0.3 * 0.3)) * (U * w.unsqueeze(0)) @ U.T
    ev, V = torch.linalg.eigh(H)
    exact = float(((V.T @ Z).square() * torch.log1p(ev.clamp_min(0.0)).unsqueeze(1)).sum(dim=0).mean().item())
    assert res["quad_lower"] <= exact <= res["quad_upper"]
    assert res["quad_upper"] - res["quad_lower"] <= 1e-6 * 30.0 + 1e-9
    assert res["lanczos_matvecs"] < 64 * 30


def test_t3_unchanged_default() -> None:
    U = torch.randn((30, 12), generator=torch.Generator().manual_seed(2540), dtype=torch.float64)
    w = torch.full((12,), 0.5, dtype=torch.float64)
    res = sensor_logdet_bounds(U, w, sigma=0.3, probes=64, lanczos_steps=10, quad_tol=None, generator=torch.Generator().manual_seed(7))
    assert res["lower"] == pytest.approx(51.87069998987688, rel=1e-15)
    assert res["upper"] == pytest.approx(63.397587721229776, rel=1e-15)
    assert res["quad_lower"] == pytest.approx(57.05776998886458, rel=1e-15)
    assert res["quad_upper"] == pytest.approx(57.0578289491068, rel=1e-15)
    assert res["lanczos_matvecs"] == 640


def test_t4_singular_jacobi_fallback_deterministic() -> None:
    U = torch.randn((30, 8), generator=torch.Generator().manual_seed(1589), dtype=torch.float64)
    w = torch.full((8,), 0.5, dtype=torch.float64)
    res = sensor_logdet_bounds(U, w, sigma=1.0, probes=64, lanczos_steps=10, quad_tol=None, generator=torch.Generator().manual_seed(7))
    Z = torch.randint(0, 2, (30, 64), generator=torch.Generator().manual_seed(7), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
    H = (U * w.unsqueeze(0)) @ U.T
    ev, V = torch.linalg.eigh(H)
    exact = float(((V.T @ Z).square() * torch.log1p(ev.clamp_min(0.0)).unsqueeze(1)).sum(dim=0).mean().item())
    assert res["quad_lower"] <= exact <= res["quad_upper"]
