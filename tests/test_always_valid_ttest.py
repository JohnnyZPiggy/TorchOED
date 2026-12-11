"""Tests for always_valid_ttest (P10 gate §226)."""
from __future__ import annotations

import math

import pytest
import torch

from torchoed.always_valid import always_valid_ttest


def _data_with_moments(n: int, s: float, v: float) -> torch.Tensor:
    """Construct length-n float64 data with sum == s and sum of squares == v."""
    c0 = s / n
    d = math.sqrt((v - n * c0 * c0) / 2.0)
    x = torch.full((n,), c0, dtype=torch.float64)
    x[-2] = c0 - d
    x[-1] = c0 + d
    return x


def _invariant_e_quadrature(x: torch.Tensor, g: float) -> float:
    """Direct 2-D quadrature of E_n = int N(d;0,g) R(d) dd from the §226 definition."""
    n = x.numel()
    u = x / torch.linalg.norm(x)
    d_lim = 10.0 * math.sqrt(g)
    nd, nr = 240, 800
    dd = 2.0 * d_lim / nd
    deltas = torch.linspace(-d_lim + 0.5 * dd, d_lim - 0.5 * dd, nd, dtype=torch.float64)
    r_lim = 14.0 + math.sqrt(n) * d_lim
    r = torch.linspace(0.0, r_lim, nr + 1, dtype=torch.float64)
    w_r = torch.ones(nr + 1, dtype=torch.float64)
    w_r[1:-1:2] = 4.0
    w_r[2:-1:2] = 2.0
    w_r *= (r_lim / nr) / 3.0
    r_pow = r.pow(n - 1) * w_r
    den = (torch.exp(-0.5 * (r[:, None] * u[None, :]).square().sum(dim=1)) * r_pow).sum()
    diff = r[:, None, None] * u[None, None, :] - deltas[None, :, None]
    log_e_term = -0.5 * diff.square().sum(dim=2)
    m_num = log_e_term.max(dim=0).values
    log_num = m_num + torch.log((torch.exp(log_e_term - m_num[None, :]) * r_pow[:, None]).sum(dim=0))
    log_prior = -0.5 * (deltas * deltas) / g - 0.5 * math.log(2.0 * math.pi * g)
    return float((torch.exp(log_prior + log_num - torch.log(den)).sum() * dd).item())


def test_always_valid_ttest_oracle_226e() -> None:
    for (n, s, v), expected in (
        ((10, 5.0, 12.0), -0.149082195777),
        ((100, 30.0, 150.0), 0.754621003615),
        ((1000, 80.0, 1100.0), -0.539713885141),
    ):
        x = _data_with_moments(n, s, v)
        res = always_valid_ttest(x, g=1.0, alpha=0.05)
        assert float(res["log_e"][n]) == pytest.approx(expected, abs=1e-10)
        if n == 100:
            assert float(res["radius"][100]) == pytest.approx(0.399409947834, abs=1e-10)
            dbar = float(x.mean())
            assert dbar - float(res["radius"][100]) == pytest.approx(-0.099409947834, abs=1e-10)
            assert dbar + float(res["radius"][100]) == pytest.approx(0.699409947834, abs=1e-10)

    r_same = always_valid_ttest(torch.tensor([1.0, 1.0], dtype=torch.float64), g=1.0)
    r_opp = always_valid_ttest(torch.tensor([1.0, -1.0], dtype=torch.float64), g=1.0)
    assert math.exp(float(r_same["log_e"][2])) == pytest.approx(math.sqrt(3.0), rel=1e-12)
    assert math.exp(float(r_opp["log_e"][2])) == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-12)
    assert float(always_valid_ttest(torch.tensor([3.7], dtype=torch.float64), g=1.0)["log_e"][1]) == pytest.approx(0.0, abs=1e-15)


def test_always_valid_ttest_quadrature_oracle() -> None:
    gen = torch.Generator().manual_seed(1587)
    for n in (2, 3, 5):
        for g in (0.5, 2.0):
            for _ in range(3):
                x = torch.randn(n, generator=gen, dtype=torch.float64)
                e_got = math.exp(float(always_valid_ttest(x, g=g)["log_e"][n]))
                e_ref = _invariant_e_quadrature(x, g)
                assert e_got == pytest.approx(e_ref, rel=1e-6)


def test_always_valid_ttest_validity_and_tuning() -> None:
    alpha, paths, horizon = 0.05, 4000, 300
    se = math.sqrt(alpha * (1.0 - alpha) / paths)
    gen = torch.Generator().manual_seed(2260)
    for tau in (0.1, 10.0):
        rej = 0
        for _ in range(paths):
            x = tau * torch.randn(horizon, generator=gen, dtype=torch.float64)
            if always_valid_ttest(x, g=1.0, alpha=alpha)["reject"]:
                rej += 1
        assert rej / paths <= alpha + 3.0 * se

    x0 = torch.randn(50, generator=gen, dtype=torch.float64)
    assert torch.allclose(
        always_valid_ttest(x0, g=1.0)["log_e"],
        always_valid_ttest(7.0 * x0, g=1.0)["log_e"],
        atol=1e-12,
        rtol=0.0,
    )

    delta_true = 0.5
    miscov = 0
    for _ in range(paths):
        x = delta_true + torch.randn(horizon, generator=gen, dtype=torch.float64)
        res = always_valid_ttest(x, g=1.0, alpha=alpha)
        if bool(((delta_true < res["lower"]) | (delta_true > res["upper"])).any()):
            miscov += 1
    assert miscov / paths <= alpha + 3.0 * se

    tuned = always_valid_ttest(x0, effect=0.2, horizon=500)
    assert float(tuned["g"]) == pytest.approx(0.03792, abs=1e-12)
    with pytest.raises(ValueError, match="no positive g"):
        always_valid_ttest(x0, effect=0.01, horizon=10)
