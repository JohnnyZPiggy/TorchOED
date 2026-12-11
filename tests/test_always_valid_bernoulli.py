"""Tests for exact Beta-mixture Bernoulli always-valid test (§221)."""

import itertools
import math

import pytest
import torch

from torchoed.always_valid import always_valid_bernoulli


def _make_stream(D: int, x: int, *, concordant: int = 4, balanced: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    t = [float(i % 2) for i in range(concordant)]
    c = list(t)
    if balanced:
        m = min(x, D - x)
        t.extend([1.0, 0.0] * m + ([1.0] * (x - m) if x > m else [0.0] * (D - x - m)))
        c.extend([0.0, 1.0] * m + ([0.0] * (x - m) if x > m else [1.0] * (D - x - m)))
    else:
        t.extend([0.0] * (D - x) + [1.0] * x)
        c.extend([1.0] * (D - x) + [0.0] * x)
    return torch.tensor(t, dtype=torch.float64), torch.tensor(c, dtype=torch.float64)


def test_section_221_oracle() -> None:
    for D, x, exp, tol in ((10, 9, 512.0 / 55.0, 1e-13), (100, 65, 11.4613939476909, 1e-12), (2000, 1100, 624.327740792102, 1e-12)):
        res = always_valid_bernoulli(*_make_stream(D, x, concordant=6), a=1.0, alpha=0.05)
        assert abs(math.exp(float(res["log_lambda"][-1])) - exp) / exp <= tol
        assert int(res["discordant"][-1]) == D and int(res["positive"][-1]) == x

    for D, x, ok in ((100, 66, True), (100, 65, False), (2000, 1082, True), (2000, 1081, False)):
        assert always_valid_bernoulli(*_make_stream(D, x, balanced=True))["reject"] is ok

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
        cache: dict[tuple[int, int], float] = {}
        lams = []
        for path in paths:
            key = (sum(p[0] != p[1] for p in path), sum(p == (1, 0) for p in path))
            if key not in cache:
                t = torch.tensor([p[0] for p in path], dtype=torch.float64)
                c = torch.tensor([p[1] for p in path], dtype=torch.float64)
                cache[key] = math.exp(float(always_valid_bernoulli(t, c, a=a)["log_lambda"][-1]))
            lams.append(cache[key])
        for p in (0.1, 0.5):
            probs = {(0, 0): (1.0 - p) ** 2, (0, 1): (1.0 - p) * p, (1, 0): p * (1.0 - p), (1, 1): p * p}
            assert abs(sum(math.prod(probs[pair] for pair in path) * lam for path, lam in zip(paths, lams)) - 1.0) <= 1e-12


def test_monte_carlo_type_i_and_coverage() -> None:
    gen = torch.Generator().manual_seed(221)
    paths, n, alpha, thresh, log2 = 2000, 3000, 0.05, -math.log(0.05), math.log(2.0)
    se = math.sqrt(alpha * (1.0 - alpha) / paths)
    t0 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.1).to(torch.float64)
    c0 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.1).to(torch.float64)
    D0, x0 = (t0 != c0).to(torch.float64).cumsum(1), ((t0 == 1.0) & (c0 == 0.0)).to(torch.float64).cumsum(1)
    ll0 = D0 * log2 + torch.lgamma(1.0 + x0) + torch.lgamma(1.0 + D0 - x0) - torch.lgamma(2.0 + D0)
    rej = (ll0 >= thresh).any(dim=1)
    t1 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.12).to(torch.float64)
    c1 = (torch.rand((paths, n), generator=gen, dtype=torch.float64) < 0.10).to(torch.float64)
    pi_true = (0.12 * 0.90) / (0.12 * 0.90 + 0.10 * 0.88)
    D1, x1 = (t1 != c1).to(torch.float64).cumsum(1), ((t1 == 1.0) & (c1 == 0.0)).to(torch.float64).cumsum(1)
    ll1 = torch.lgamma(1.0 + x1) + torch.lgamma(1.0 + D1 - x1) - torch.lgamma(2.0 + D1) - x1 * math.log(pi_true) - (D1 - x1) * math.log(1.0 - pi_true)
    cov = (ll1 < thresh).all(dim=1)
    for i in range(20):
        r0 = always_valid_bernoulli(t0[i], c0[i], a=1.0, alpha=alpha)
        assert r0["reject"] is bool(rej[i]) and float((r0["log_lambda"][1:] - ll0[i]).abs().max()) <= 1e-12
        r1 = always_valid_bernoulli(t1[i], c1[i], a=1.0, alpha=alpha)
        assert (float(r1["pi_lower"][-1]) <= pi_true <= float(r1["pi_upper"][-1])) is bool(cov[i])
    assert int(rej.sum()) / paths <= alpha + 3.0 * se
    assert int(cov.sum()) / paths >= (1.0 - alpha) - 3.0 * se


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        always_valid_bernoulli(torch.tensor([0.0, 2.0], dtype=torch.float64), torch.tensor([0.0, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        always_valid_bernoulli(torch.tensor([0.0, 1.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64))
