"""Tests for exact Beta-mixture Bernoulli always-valid test (§221)."""

import itertools
import math
import pytest
import torch

from torchoed.always_valid import always_valid_bernoulli


def _make_stream(D: int, x: int, *, concordant: int = 4, balanced: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    t_list = [float(i % 2) for i in range(concordant)]
    c_list = list(t_list)
    if balanced:
        m = min(x, D - x)
        for _ in range(m):
            t_list.extend((1.0, 0.0))
            c_list.extend((0.0, 1.0))
        if x > m:
            t_list.extend([1.0] * (x - m)); c_list.extend([0.0] * (x - m))
        else:
            t_list.extend([0.0] * (D - x - m)); c_list.extend([1.0] * (D - x - m))
    else:
        t_list.extend([0.0] * (D - x) + [1.0] * x)
        c_list.extend([1.0] * (D - x) + [0.0] * x)
    return torch.tensor(t_list, dtype=torch.float64), torch.tensor(c_list, dtype=torch.float64)


def test_section_221_oracle() -> None:
    for D, x, exp, tol in ((10, 9, 512.0 / 55.0, 1e-13), (100, 65, 11.4613939476909, 1e-12), (2000, 1100, 624.327740792102, 1e-12)):
        res = always_valid_bernoulli(*_make_stream(D, x, concordant=6), a=1.0, alpha=0.05)
        assert abs(math.exp(float(res["log_lambda"][-1])) - exp) / exp <= tol
        assert int(res["discordant"][-1]) == D and int(res["positive"][-1]) == x

    assert always_valid_bernoulli(*_make_stream(100, 66, balanced=True))["reject"] is True
    assert always_valid_bernoulli(*_make_stream(100, 65, balanced=True))["reject"] is False
    assert always_valid_bernoulli(*_make_stream(2000, 1082, balanced=True))["reject"] is True
    assert always_valid_bernoulli(*_make_stream(2000, 1081, balanced=True))["reject"] is False

    t_lo = torch.tensor(([0.0, 1.0] * 9 + [1.0, 1.0]) * 100, dtype=torch.float64)
    res_lo = always_valid_bernoulli(t_lo, 1.0 - t_lo, a=1.0, alpha=0.05)
    t_hi = torch.tensor(([1.0, 1.0] + [1.0, 0.0] * 9) * 100, dtype=torch.float64)
    res_hi = always_valid_bernoulli(t_hi, 1.0 - t_hi, a=1.0, alpha=0.05)
    assert abs(float(res_lo["pi_lower"][-1]) - 0.509504785569220) <= 1e-10
    assert abs(float(res_hi["pi_upper"][-1]) - 0.590057693516701) <= 1e-10
    assert float(res_lo["delta_lower"][-1]) == 0.0
    assert abs(float(res_hi["delta_upper"][-1]) - (2.0 * float(res_hi["pi_upper"][-1]) - 1.0)) <= 1e-15


def test_exact_martingale_enumeration() -> None:
    paths = list(itertools.product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=5))
    for a in (1.0, 0.5):
        lams = [
            math.exp(float(always_valid_bernoulli(
                torch.tensor([p[0] for p in path], dtype=torch.float64),
                torch.tensor([p[1] for p in path], dtype=torch.float64),
                a=a,
            )["log_lambda"][-1]))
            for path in paths
        ]
        for p in (0.1, 0.5):
            probs = {(0, 0): (1.0 - p) ** 2, (0, 1): (1.0 - p) * p, (1, 0): p * (1.0 - p), (1, 1): p * p}
            total = sum(math.prod(probs[pair] for pair in path) * lam for path, lam in zip(paths, lams))
            assert abs(total - 1.0) <= 1e-12


def test_monte_carlo_type_i_and_coverage() -> None:
    gen = torch.Generator().manual_seed(221)
    paths, n, alpha = 2000, 3000, 0.05
    t_h0 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.1).to(torch.float64)
    c_h0 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.1).to(torch.float64)
    rej = sum(int(always_valid_bernoulli(t_h0[i], c_h0[i], a=1.0, alpha=alpha)["reject"]) for i in range(paths))
    se = math.sqrt(alpha * (1.0 - alpha) / paths)
    assert rej / paths <= alpha + 3.0 * se

    t_h1 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.12).to(torch.float64)
    c_h1 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.10).to(torch.float64)
    pi_true = (0.12 * 0.90) / (0.12 * 0.90 + 0.10 * 0.88)
    cov = sum(
        int(float(r["pi_lower"][-1]) <= pi_true <= float(r["pi_upper"][-1]))
        for r in (always_valid_bernoulli(t_h1[i], c_h1[i], a=1.0, alpha=alpha) for i in range(paths))
    )
    assert cov / paths >= (1.0 - alpha) - 3.0 * se


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        always_valid_bernoulli(torch.tensor([0.0, 2.0], dtype=torch.float64), torch.tensor([0.0, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        always_valid_bernoulli(torch.tensor([0.0, 1.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64))
