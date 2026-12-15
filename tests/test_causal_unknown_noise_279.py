"""Tests for P16 gate §279: normal-inverse-gamma node posterior and unknown-noise allocation."""

import math
import pytest
import torch

from torchoed.causal import (
    effect_allocation, effect_posterior, nig_node_posterior, scm_parent_covariances, total_effect_gradient,
)


def _sample_with_gram(gram: torch.Tensor, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn((n, 2), generator=g, dtype=torch.float64))
    XY = Q @ torch.linalg.cholesky(gram).T
    return XY[:, :1], XY[:, 1]


def test_oracle_279e_chain() -> None:
    Phi2, y2 = _sample_with_gram(torch.tensor([[10.0, 8.0], [8.0, 12.0]], dtype=torch.float64), 10, 2791)
    Phi3, y3 = _sample_with_gram(torch.tensor([[12.0, 6.0], [6.0, 9.0]], dtype=torch.float64), 10, 2792)
    p2, p3 = nig_node_posterior(Phi2, y2, 3.0, 2.0, 1.0), nig_node_posterior(Phi3, y3, 3.0, 2.0, 1.0)
    assert abs(p2["shape"] - 8.0) < 1e-13 and abs(p3["shape"] - 8.0) < 1e-13
    assert abs(float(p2["precision"].item()) - 11.0) < 1e-13 and abs(float(p3["precision"].item()) - 13.0) < 1e-13
    assert abs(float(p2["mean"].item()) - 8.0 / 11.0) < 1e-13 and abs(float(p3["mean"].item()) - 6.0 / 13.0) < 1e-13
    assert abs(p2["scale"] - 56.0 / 11.0) < 1e-13 and abs(p3["scale"] - 133.0 / 26.0) < 1e-13
    assert abs(float(p2["covariance"].item()) - 8.0 / 121.0) < 1e-13 and abs(float(p3["covariance"].item()) - 19.0 / 338.0) < 1e-13
    parents = torch.tensor([[False, False, False], [True, False, False], [False, True, False]])
    em, ev = torch.empty(0, dtype=torch.float64), torch.empty((0, 0), dtype=torch.float64)
    eff = effect_posterior([em, p2["mean"], p3["mean"]], [ev, p2["covariance"], p3["covariance"]], parents, 0, 2)
    assert abs(eff["mean"] - 48.0 / 143.0) < 1e-13 and abs(eff["variance"] - 972.0 / 20449.0) < 1e-13


def test_independent_oracle_quadrature() -> None:
    integrate = pytest.importorskip("scipy.integrate")
    g = torch.Generator().manual_seed(279)
    Phi = torch.randn((5, 1), generator=g, dtype=torch.float64)
    y = 0.8 * Phi[:, 0] + 0.5 * torch.randn(5, generator=g, dtype=torch.float64)
    a, b, tau = 2.5, 1.5, 0.7
    post = nig_node_posterior(Phi, y, a=a, b=b, tau=tau)
    xs, ys, power, inv_t2 = Phi[:, 0].tolist(), y.tolist(), a + 4.0, 1.0 / (tau * tau)

    def unnorm(w: float, s: float) -> float:
        rss = sum((yi - w * xi) ** 2 for xi, yi in zip(xs, ys))
        return math.exp(-power * math.log(s) - (b + 0.5 * (rss + inv_t2 * w * w)) / s)

    kw = dict(epsabs=1e-10, epsrel=1e-9)
    Z = integrate.dblquad(unnorm, 0.0, math.inf, -math.inf, math.inf, **kw)[0]
    ew = integrate.dblquad(lambda w, s: w * unnorm(w, s), 0.0, math.inf, -math.inf, math.inf, **kw)[0]
    ew2 = integrate.dblquad(lambda w, s: w * w * unnorm(w, s), 0.0, math.inf, -math.inf, math.inf, **kw)[0]
    es = integrate.dblquad(lambda w, s: s * unnorm(w, s), 0.0, math.inf, -math.inf, math.inf, **kw)[0]
    m, v = float(post["mean"].item()), float(post["covariance"].item())
    assert abs(m - ew / Z) / abs(ew / Z) < 1e-7
    assert abs((v + m * m) - ew2 / Z) / abs(ew2 / Z) < 1e-7
    assert abs(post["scale"] / (post["shape"] - 1.0) - es / Z) / abs(es / Z) < 1e-7


def test_279d_allocation_equivalence() -> None:
    B = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    parents, targets, n, tau = B != 0.0, [(), (0,), (1,), (2,)], 10, 1.0
    s_plan = torch.tensor([0.7, 1.3, 0.9], dtype=torch.float64)
    moments = scm_parent_covariances(B, parents, targets, s_plan.sqrt())
    _, c = total_effect_gradient(B, parents, source=0, target=2)
    res = effect_allocation(moments, targets, n, torch.ones(3, dtype=torch.float64), [s_plan[j] * torch.outer(c[j], c[j]) for j in range(3)], tau=tau)
    xi = res["weights"]
    val = sum(
        float((s_plan[j] * (c[j] @ torch.linalg.solve((tau ** -2) * torch.eye(1, dtype=torch.float64) + sum(n * xi[t] * moments[t][j] for t, T in enumerate(targets) if j not in T), c[j]))).item())
        for j in (1, 2)
    )
    assert abs(res["value"] - val) < 1e-12


def test_shape_le_1_and_validation() -> None:
    p0 = nig_node_posterior(torch.empty((0, 2), dtype=torch.float64), torch.empty(0, dtype=torch.float64), 0.5, 1.0)
    assert p0["covariance"] is None and p0["shape"] == 0.5 and p0["scale"] == 1.0
    Phi, y = torch.ones((3, 1), dtype=torch.float64), torch.ones(3, dtype=torch.float64)
    for kw in (dict(a=0.0, b=1.0), dict(a=1.0, b=-1.0), dict(a=1.0, b=1.0, tau=0.0)):
        with pytest.raises(ValueError):
            nig_node_posterior(Phi, y, **kw)
    with pytest.raises(ValueError):
        nig_node_posterior(Phi, torch.ones(2, dtype=torch.float64), 1.0, 1.0)
    with pytest.raises(ValueError):
        nig_node_posterior(torch.ones((3, 0), dtype=torch.float64), y, 1.0, 1.0)
