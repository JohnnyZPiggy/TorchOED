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
            rad = float(res["radius"][100])
            dbar = float(x.mean())
            assert rad == pytest.approx(0.399409947834, abs=1e-10)
            assert (dbar - rad, dbar + rad) == pytest.approx((-0.099409947834, 0.699409947834), abs=1e-10)

    assert math.exp(float(always_valid_ttest(torch.tensor([1.0, 1.0], dtype=torch.float64), g=1.0)["log_e"][2])) == pytest.approx(math.sqrt(3.0), rel=1e-12)
    assert math.exp(float(always_valid_ttest(torch.tensor([1.0, -1.0], dtype=torch.float64), g=1.0)["log_e"][2])) == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-12)
    assert float(always_valid_ttest(torch.tensor([3.7], dtype=torch.float64), g=1.0)["log_e"][1]) == pytest.approx(0.0, abs=1e-15)


def test_always_valid_ttest_quadrature_oracle() -> None:
    quad = pytest.importorskip("scipy.integrate").quad
    gen = torch.Generator().manual_seed(1587)
    for n in (2, 3, 5):
        for g in (0.5, 2.0):
            norm = math.sqrt(2.0 * math.pi * g)
            for _ in range(3):
                x = torch.randn(n, generator=gen, dtype=torch.float64)
                u = (x / torch.linalg.norm(x)).tolist()
                r_int = lambda d: quad(lambda r: math.exp(-0.5 * sum((r * ui - d) ** 2 for ui in u)) * r ** (n - 1), 0.0, math.inf)[0]
                den = r_int(0.0)
                e_ref = quad(lambda d: math.exp(-0.5 * d * d / g) / norm * r_int(d) / den, -math.inf, math.inf)[0]
                assert math.exp(float(always_valid_ttest(x, g=g)["log_e"][n])) == pytest.approx(e_ref, rel=1e-6)


def test_always_valid_ttest_validity_and_tuning() -> None:
    alpha, paths, horizon = 0.05, 4000, 300
    se = math.sqrt(alpha * (1.0 - alpha) / paths)
    gen = torch.Generator().manual_seed(2260)
    for tau in (0.1, 10.0):
        rej = sum(bool(always_valid_ttest(tau * torch.randn(horizon, generator=gen, dtype=torch.float64), g=1.0, alpha=alpha)["reject"]) for _ in range(paths))
        assert rej / paths <= alpha + 3.0 * se

    x0 = torch.randn(50, generator=gen, dtype=torch.float64)
    assert torch.allclose(always_valid_ttest(x0, g=1.0)["log_e"], always_valid_ttest(7.0 * x0, g=1.0)["log_e"], atol=1e-12, rtol=0.0)

    delta_true = 0.5
    miscov = 0
    for _ in range(paths):
        res = always_valid_ttest(delta_true + torch.randn(horizon, generator=gen, dtype=torch.float64), g=1.0, alpha=alpha)
        miscov += int(((delta_true < res["lower"]) | (delta_true > res["upper"])).any())
    assert miscov / paths <= alpha + 3.0 * se

    assert float(always_valid_ttest(x0, effect=0.2, horizon=500)["g"]) == pytest.approx(0.03792, abs=1e-12)
    with pytest.raises(ValueError, match="no positive g"):
        always_valid_ttest(x0, effect=0.01, horizon=10)
