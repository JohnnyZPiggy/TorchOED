"""Tests for §228 Bernstein probe count and Gaussian probes in sensor_logdet_bounds (#1589)."""
from __future__ import annotations

import math

import pytest
import torch

from torchoed.solvers.sensor import sensor_logdet_bounds


def _bernstein_s(r_hat: float, eta: float, delta: float, gaussian: bool) -> int:
    c = 4.0 if gaussian else 16.0
    return max(1, math.ceil((c + 4.0 * eta) * r_hat * math.log(2.0 / delta) / (eta * eta)))


def test_section_228d_counts() -> None:
    U = torch.eye(30, dtype=torch.float64)
    w = torch.ones(30, dtype=torch.float64)
    gen = torch.Generator().manual_seed(228)
    r_g = sensor_logdet_bounds(U, w, sigma=math.sqrt(2.0), probes=None, eta=0.1, delta=0.05, gaussian=True, generator=gen)
    r_r = sensor_logdet_bounds(U, w, sigma=math.sqrt(2.0), probes=None, eta=0.1, delta=0.05, gaussian=False, generator=gen)
    assert r_g["probes"] == 1624 and r_g["delta"] == 0.05
    assert r_r["probes"] == 4000 and r_r["delta"] == 0.05

    for r_hat, exp_g, exp_r in (
        (1e-4, 1, 1),
        (1e-3, 2, 7),
        (1e-2, 17, 61),
        (0.1, 163, 605),
        (1.0, 1624, 6050),
        (1.0 / 30.0, 55, 202),
    ):
        assert _bernstein_s(r_hat, 0.1, 0.05, True) == exp_g
        assert _bernstein_s(r_hat, 0.1, 0.05, False) == exp_r

    with pytest.raises(ValueError, match="delta"):
        sensor_logdet_bounds(U, w, probes=None, delta=1.0)


def test_section_228_coverage_dense_oracle() -> None:
    n, m = 60, 12
    gen = torch.Generator().manual_seed(15890)
    Q, _ = torch.linalg.qr(torch.randn((n, m), generator=gen, dtype=torch.float64))
    w = torch.ones(m, dtype=torch.float64)
    spectra = {
        "dominant": torch.tensor([10.0] + [0.1] * (m - 1), dtype=torch.float64),
        "decaying": torch.tensor([2.0 / (i + 1) for i in range(m)], dtype=torch.float64),
        "flat": torch.full((m,), 0.5, dtype=torch.float64),
    }
    for svals in spectra.values():
        U = Q * svals.sqrt().unsqueeze(0)
        H = U @ U.T
        T = float(torch.logdet(torch.eye(n, dtype=torch.float64) + H).item())
        for gauss in (True, False):
            res = sensor_logdet_bounds(U, w, probes=None, eta=0.1, delta=0.05, gaussian=gauss, generator=torch.Generator().manual_seed(42))
            assert res["lower"] <= T <= res["upper"]
        # Use eta=0.3 (s=214) so 200 repetitions x 3 spectra run well under 30 s.
        failures = 0
        for rep in range(200):
            res = sensor_logdet_bounds(U, w, probes=None, eta=0.3, delta=0.05, gaussian=True, generator=torch.Generator().manual_seed(1000 + rep))
            if not (res["lower"] <= T <= res["upper"]):
                failures += 1
        assert failures <= 19


def test_section_228_fixed_probes_regression() -> None:
    U = torch.randn((30, 8), generator=torch.Generator().manual_seed(1589), dtype=torch.float64)
    w = torch.full((8,), 0.5, dtype=torch.float64)
    res = sensor_logdet_bounds(U, w, generator=torch.Generator().manual_seed(2280))
    assert res["lower"] == pytest.approx(19.768873237997767, rel=1e-15)
    assert res["upper"] == pytest.approx(24.16195617977505, rel=1e-15)
    assert res["delta"] == pytest.approx(0.05, rel=1e-15)
    assert res["probes"] == 4000
