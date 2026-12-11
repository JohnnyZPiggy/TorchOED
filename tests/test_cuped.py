"""Tests for exact ANCOVA/CUPED power, sample size, and estimator (§218)."""

import math

import pytest
import torch

from torchoed.analysis import _f_survival
from torchoed.cuped import ancova_power, cuped_estimate
from torchoed.information import _coefficient_power


def test_section_218_oracle() -> None:
    r63 = ancova_power(0.5, 63, k=0, r2=0.0, sigma_y=1.0, alpha=0.05)
    r64 = ancova_power(0.5, 64, k=0, r2=0.0, sigma_y=1.0, alpha=0.05)
    assert abs(r63["power"] - 0.7951683381) <= 1e-9
    assert abs(r64["power"] - 0.8014595579) <= 1e-9
    assert ancova_power(0.5, k=0, r2=0.0, sigma_y=1.0, alpha=0.05, power=0.8)["n"] == 64

    for n_arm, exp in ((31, 0.7749529796), (32, 0.7884175318), (33, 0.8011904500), (34, 0.8132964221)):
        res = ancova_power(0.5, n_arm, k=1, r2=0.5, sigma_y=1.0, alpha=0.05)
        assert abs(res["power"] - exp) <= 1e-9
        if n_arm == 32:
            assert abs(res["variance_factor"] - 61.0 / 60.0) <= 1e-15
            assert abs(res["cuped_variance"] - 1.0 / 32.0) <= 1e-15
    assert ancova_power(0.5, k=1, r2=0.5, sigma_y=1.0, alpha=0.05, power=0.8)["n"] == 33


def test_independent_midpoint_quadrature() -> None:
    M = 200_001
    u = (torch.arange(M, dtype=torch.float64) + 0.5) / M
    for n_arm in (6, 15):
        N, k, r2, delta = 2 * n_arm, 2, 0.3, 0.9
        b = 0.5 * (N - k - 1)
        dens = b * (1.0 - u).pow(b - 1.0)
        lam = (delta * delta / ((1.0 - r2) * (2.0 / n_arm))) * (1.0 - u)
        ref = float((dens * _coefficient_power(lam, N - k - 2, 0.05, r=1)).mean().item())
        got = ancova_power(delta, n_arm, k=k, r2=r2, alpha=0.05)["power"]
        assert abs(got - ref) / ref <= 1e-8


def test_monte_carlo_power_and_variance() -> None:
    gen = torch.Generator().manual_seed(218)
    trials, n_arm, k, r2, delta = 20_000, 10, 1, 0.5, 0.8
    N, df = 2 * n_arm, 2 * n_arm - k - 2
    pwr_res = ancova_power(delta, n_arm, k=k, r2=r2, sigma_y=1.0, alpha=0.05)
    assert abs(pwr_res["power"] - 0.640184) <= 1e-5

    t_vec = torch.cat((torch.zeros(n_arm, dtype=torch.float64), torch.ones(n_arm, dtype=torch.float64)))
    X = torch.randn((trials, N, 1), generator=gen, dtype=torch.float64)
    eps = math.sqrt(1.0 - r2) * torch.randn((trials, N), generator=gen, dtype=torch.float64)
    y = delta * t_vec[None, :] + math.sqrt(r2) * X[:, :, 0] + eps

    # Check cuped_estimate matches vectorized batch OLS and p-values on first 5 trials
    ones = torch.ones((trials, N, 1), dtype=torch.float64)
    Z = torch.cat((ones, t_vec.view(1, N, 1).expand(trials, N, 1), X), dim=2)
    ZTZ = Z.transpose(1, 2) @ Z
    coef = torch.linalg.solve(ZTZ, (Z.transpose(1, 2) @ y.unsqueeze(-1))).squeeze(-1)
    rss = (y - (Z @ coef.unsqueeze(-1)).squeeze(-1)).square().sum(dim=1)
    ztz_inv = torch.linalg.inv(ZTZ)
    eff = coef[:, 1]
    se = torch.sqrt(rss / df * ztz_inv[:, 1, 1])
    t_stat = eff / se
    p_vals = _f_survival(t_stat.square(), 1, df)
    for idx in range(5):
        est = cuped_estimate(y[idx], t_vec, X[idx])
        assert (
            abs(est["effect"] - float(eff[idx])) <= 1e-12
            and abs(est["se"] - float(se[idx])) <= 1e-12
            and est["df"] == df
            and abs(est["p_value"] - float(p_vals[idx])) <= 1e-12
        )

    rej_rate = float((p_vals < 0.05).to(torch.float64).mean().item())
    pwr_se = math.sqrt(pwr_res["power"] * (1.0 - pwr_res["power"]) / trials)
    assert abs(rej_rate - pwr_res["power"]) <= 3.0 * pwr_se
    emp_var = float(eff.var(unbiased=True).item())
    true_var = pwr_res["cuped_variance"] * pwr_res["variance_factor"]
    assert abs(emp_var - true_var) <= 3.0 * true_var * math.sqrt(2.0 / (trials - 1))


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        ancova_power(0.5, 30, k=1, r2=1.0)
    with pytest.raises(ValueError):
        ancova_power(0.5, 30, k=1, r2=0.5, power=0.8)
