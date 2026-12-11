"""Tests for §229 certified one-sided probe count in sensor_a_certificate."""
from __future__ import annotations

import math

import pytest
import torch

from torchoed.certificates.sensor import sensor_a_certificate


def _oracle_instance() -> tuple[torch.Tensor, torch.Tensor]:
    u = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=torch.float64)
    w = torch.full((4,), 0.5, dtype=torch.float64)
    return u, w


def test_sensor_a_probe_count_oracle_229d() -> None:
    u, w = _oracle_instance()
    r0 = sensor_a_certificate(u, w, 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, sigma=1.0, probes=None, eps=0.1, delta=0.05, generator=torch.Generator().manual_seed(1))
    r1 = sensor_a_certificate(u, w, 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, sigma=1.0, probes=None, eps=0.1, delta=0.05, generator=torch.Generator().manual_seed(1), gamma_trace_lower=3.0)
    assert r0["probes"] == 1319
    assert r1["probes"] == 879

    eps, delta = 0.1, 0.05
    for rho, expected in ((1e-5, 1), (1e-4, 1), (1e-3, 2), (1e-2, 14), (0.1, 132), (1.0, 1319)):
        s1 = max(1, math.ceil(4.0 * (1.0 + eps) * rho * math.log(1.0 / delta) / (eps * eps)))
        assert s1 == expected

    with pytest.raises(ValueError, match="gamma_trace_lower"):
        sensor_a_certificate(u, w, 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, gamma_trace_lower=0.0)


def test_sensor_a_probe_count_coverage() -> None:
    n, m, k, eps, delta = 60, 40, 10, 0.3, 0.05
    u = torch.randn(n, m, generator=torch.Generator().manual_seed(229), dtype=torch.float64)
    w = torch.full((m,), k / m, dtype=torch.float64)
    phi_true = float(torch.trace(torch.linalg.inv(torch.eye(n, dtype=torch.float64) + u @ (w[:, None] * u.T))).item())
    failures = 0
    for seed in range(200):
        res = sensor_a_certificate(u, w, k, gamma_half=lambda v: v, gamma_norm_bound=1.0, sigma=1.0, probes=None, eps=eps, delta=delta, generator=torch.Generator().manual_seed(1000 + seed))
        if float(res["phi_lower"]) > phi_true:
            failures += 1
    assert failures <= 19


def test_sensor_a_probe_count_regression_explicit_probes() -> None:
    u, w = _oracle_instance()
    res = sensor_a_certificate(u, w, 2, gamma_half=lambda v: v, gamma_norm_bound=1.0, sigma=1.0, probes=777, eps=0.1, delta=0.05, generator=torch.Generator().manual_seed(1602))
    # Exact main (35669a6ec975) values for probes=777, seed=1602:
    assert res["gap_upper"] == pytest.approx(1.1102230246251565e-16, rel=1e-15)
    assert res["phi_lower"] == pytest.approx(1.5060515060515063, rel=1e-15)
    assert res["efficiency_lower"] == pytest.approx(0.9999999999999999, rel=1e-15)
    assert torch.allclose(res["c_lower"], torch.tensor([0.3333333333333334, 0.3333333333333334, 0.3333333333333334, 0.3333333333333333], dtype=torch.float64), rtol=1e-15, atol=0.0)
    assert torch.allclose(res["c_upper"], torch.tensor([0.3333333333333334, 0.3333333333333334, 0.3333333333333334, 0.3333333333333333], dtype=torch.float64), rtol=1e-15, atol=0.0)
    assert res["probes"] == 777
    assert res["delta"] == 0.05
    assert res["cg_iterations"] == 2
