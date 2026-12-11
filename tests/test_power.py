"""Tests for exact two-sided power and sample size for means and proportions."""

import math
import pytest
import torch

from torchoed.power import cohen_h, power_means, power_proportions


def test_null_identity_and_validation() -> None:
    for n in (5, 20):
        for kind in ("two-sample", "one-sample", "paired"):
            assert abs(float(power_means(0.0, n, alpha=0.05, kind=kind)["power"]) - 0.05) <= 1e-12
        for kind in ("two-sample", "one-sample"):
            assert abs(power_proportions(0.0, float(n), alpha=0.05, kind=kind)["power"] - 0.05) <= 1e-15
    with pytest.raises(ValueError):
        power_means(0.5)
    with pytest.raises(ValueError):
        power_means(0.0, power=0.8)
    with pytest.raises(ValueError):
        cohen_h(1.2, 0.5)


def test_independent_mc_oracle_means() -> None:
    gen = torch.Generator().manual_seed(1497)
    alpha = 0.05
    for d, n, kind in ((0.75, 20, "two-sample"), (0.5, 15, "one-sample")):
        exact = float(power_means(d, n, alpha=alpha, kind=kind)["power"])
        def _t_abs(m: int, delta: float) -> torch.Tensor:
            if kind == "two-sample":
                x = torch.randn((m, n), generator=gen, dtype=torch.float32) + delta
                y = torch.randn((m, n), generator=gen, dtype=torch.float32)
                sp2 = 0.5 * (x.var(dim=1, unbiased=True) + y.var(dim=1, unbiased=True))
                return (x.mean(dim=1) - y.mean(dim=1)).abs() / torch.sqrt(2.0 * sp2 / n)
            x = torch.randn((m, n), generator=gen, dtype=torch.float32) + delta
            return x.mean(dim=1).abs() / (x.std(dim=1, unbiased=True) / math.sqrt(n))
        # Chunked 10^6 null t-stats for empirical (1 - alpha) quantile
        null_t = torch.cat([_t_abs(200_000, 0.0) for _ in range(5)])
        crit = float(torch.kthvalue(null_t, int(round((1.0 - alpha) * 1_000_000))).values.item())
        alt_t = _t_abs(200_000, d)
        p_mc = float((alt_t > crit).float().mean().item())
        se = math.sqrt(p_mc * (1.0 - p_mc) / 200_000)
        assert abs(exact - p_mc) <= 4.0 * se + 0.002


def test_sample_size_round_trip() -> None:
    for target in (0.8, 0.9):
        for d in (0.3, 0.5, 0.8):
            for kind in ("two-sample", "one-sample"):
                rm = power_means(d, power=target, kind=kind)
                n_m = int(rm["n"])
                assert float(rm["power"]) >= target
                assert float(power_means(d, n_m - 1, kind=kind)["power"]) < target
                rp = power_proportions(d, power=target, kind=kind)
                assert abs(rp["power"] - target) <= 1e-10
                assert abs(power_proportions(d, rp["n"], kind=kind)["power"] - target) <= 1e-10
