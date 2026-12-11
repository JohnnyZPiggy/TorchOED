"""Tests for mixture-SPRT always-valid p-values and confidence sequences (§216)."""

from __future__ import annotations

import math

import pytest
import torch

from torchoed.always_valid import always_valid_test, msprt_tau2


def test_gate_oracle_216():
    x100 = torch.full((100,), 0.25, dtype=torch.float64)
    r100 = always_valid_test(x100, v=1.0, theta0=0.0, tau2=1.0, alpha=0.05)
    assert math.exp(r100["log_lambda"][100].item()) == pytest.approx(2.195696147048, rel=1e-12)
    assert r100["radius"][100].item() == pytest.approx(0.3273018624235, rel=1e-12)

    r1000 = always_valid_test(torch.zeros(1000, dtype=torch.float64), v=1.0, tau2=1.0, alpha=0.05)
    assert r1000["radius"][1000].item() == pytest.approx(0.1136359078186, rel=1e-12)

    x_bern = torch.cat([torch.ones(100, dtype=torch.float64), torch.zeros(9900, dtype=torch.float64)])
    r_bern = always_valid_test(x_bern, v=0.5, theta0=0.0, tau2=1.0, alpha=0.05)
    assert r_bern["log_lambda"][10000].item() == pytest.approx(-3.951818773143, abs=1e-11)

    assert msprt_tau2(1.0, 1, 0.05) == pytest.approx(8.211968062068, rel=1e-11)


def test_independent_quadrature_and_cs_duality():
    g = torch.Generator().manual_seed(216)
    alpha = 0.05
    thresh = -math.log(alpha)

    for n in (1, 7, 50, 300, 2000):
        v = float(torch.empty(1, dtype=torch.float64).uniform_(0.2, 3.0, generator=g).item())
        tau2 = float(torch.empty(1, dtype=torch.float64).uniform_(0.1, 2.5, generator=g).item())
        theta0 = float(torch.empty(1, dtype=torch.float64).uniform_(-2.0, 2.0, generator=g).item())
        x = theta0 + math.sqrt(v) * torch.randn(n, dtype=torch.float64, generator=g)

        res = always_valid_test(x, v=v, theta0=theta0, tau2=tau2, alpha=alpha)

        tau = math.sqrt(tau2)
        grid = torch.linspace(theta0 - 14.0 * tau, theta0 + 14.0 * tau, 200_001, dtype=torch.float64)
        dtheta = float(grid[1] - grid[0])
        sum_x = float(x.sum().item())
        sum_x2 = float((x * x).sum().item())
        ss0 = float(((x - theta0) ** 2).sum().item())
        log_lr = -0.5 * ((sum_x2 - 2.0 * grid * sum_x + n * grid * grid) - ss0) / v
        log_prior = -0.5 * math.log(2.0 * math.pi * tau2) - 0.5 * (grid - theta0) ** 2 / tau2
        w = torch.full_like(grid, dtheta)
        w[0] *= 0.5
        w[-1] *= 0.5
        log_lam_quad = torch.logsumexp(log_lr + log_prior + torch.log(w), dim=0).item()
        assert math.exp(res["log_lambda"][n].item()) == pytest.approx(
            math.exp(log_lam_quad), rel=1e-9
        )

        lo_n, hi_n = res["lower"][n].item(), res["upper"][n].item()
        span = max(hi_n - lo_n, 1e-3)
        thetas = torch.linspace(lo_n - 0.5 * span, hi_n + 0.5 * span, 20, dtype=torch.float64)
        for th in thetas.tolist():
            r_th = always_valid_test(x, v=v, theta0=th, tau2=tau2, alpha=alpha)
            inside = lo_n < th < hi_n
            below = bool((r_th["log_lambda"] < thresh).all().item())
            assert inside == below


def test_monte_carlo_validity():
    g = torch.Generator().manual_seed(2026)
    alpha = 0.05
    n_paths, horizon = 4000, 2000
    rejects = 0
    for _ in range(n_paths):
        x = torch.randn(horizon, dtype=torch.float64, generator=g)
        if always_valid_test(x, v=1.0, horizon=horizon, alpha=alpha)["reject"]:
            rejects += 1
    frac = rejects / n_paths
    assert frac <= alpha + 3.0 * math.sqrt(alpha * (1.0 - alpha) / n_paths)


def test_validation():
    x = torch.zeros(4, dtype=torch.float64)
    with pytest.raises(ValueError):
        always_valid_test(x, v=0.0, tau2=1.0)
    with pytest.raises(ValueError):
        always_valid_test(x, v=1.0, tau2=1.0, horizon=10)
