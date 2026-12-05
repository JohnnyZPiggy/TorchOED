import math
import time

import pytest
import torch
from torchoed import box_certificate, continuous_design, polynomial_features
from torchoed.continuous import _vertex_alpha


@pytest.mark.parametrize("k,d,p,alpha,expected", [
    (1, 57., 3, 9/28, math.log(6859/338688)),
    (2, 29/4, 6, 1/30, -4.610280984725084)])
def test_vertex_determinants(k, d, p, alpha, expected):
    assert _vertex_alpha(d, 0., p, 0., "D") == pytest.approx(alpha, rel=1e-14)
    X = torch.tensor([[-.5], [0.], [.5]], dtype=torch.float64) if k == 1 else torch.cartesian_prod(*[torch.tensor([-1., 0., 1.], dtype=torch.float64)]*2)
    F = polynomial_features(X, 2); v = polynomial_features(torch.ones(1, k, dtype=X.dtype), 2)[0]
    M = (1-alpha)*(F.mT@F/len(F))+alpha*torch.outer(v, v)
    assert float(torch.linalg.slogdet(M).logabsdet) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("criterion", ["A", "I"])
def test_line_search_dense_oracle(criterion):
    gen = torch.Generator().manual_seed(0)
    R = torch.randn(4, 4, dtype=torch.float64, generator=gen)
    M = R@R.mT+torch.eye(4, dtype=R.dtype)
    A = torch.randn(4, 4, dtype=R.dtype, generator=gen)
    B = A@A.mT+torch.eye(4, dtype=R.dtype)
    v = 5*torch.randn(4, dtype=R.dtype, generator=gen); H = torch.linalg.inv(M)
    d, h, C = float(v@H@v), float(v@H@B@H@v), float((B@H).trace())
    assert h > C
    alpha = _vertex_alpha(d, h, 4, C, criterion)
    grid = torch.arange(100000, dtype=R.dtype)/100000
    matrices = (1-grid[:, None, None])*M+grid[:, None, None]*torch.outer(v, v)
    costs = (B@torch.linalg.inv(matrices)).diagonal(dim1=-2, dim2=-1).sum(-1)
    assert abs(alpha-float(grid[costs.argmin()])) <= 1e-5
    M_alpha = (1-alpha)*M+alpha*torch.outer(v, v)
    cost = float((B@torch.linalg.inv(M_alpha)).trace())
    assert cost <= float(costs.min())+1e-12*abs(float(costs.min()))


@pytest.mark.parametrize("k,criterion", [(1, "D"), (1, "A"), (2, "D"), (2, "A")])
def test_convergence_and_certificate(k, criterion):
    X0 = torch.tensor([[-.5], [0.], [.5]], dtype=torch.float64) if (k, criterion) == (1, "D") else None
    tick = time.perf_counter(); result = continuous_design(k, criterion, X0=X0)
    print(k, criterion, result["iterations"], result["depth"], time.perf_counter()-tick)
    assert result["reason"] == "target"
    expected = math.log(4/27) if (k, criterion) == (1, "D") else -8. if (k, criterion) == (1, "A") else -4.47177641934328
    if criterion == "D" or k == 1:
        assert result["value"] == pytest.approx(expected, rel=1e-5 if criterion == "A" else 0, abs=1e-6)
    if (k, criterion) == (1, "D"):
        endpoints = (result["X"].abs() >= 1-1e-9).flatten()
        assert float(result["weights"][endpoints].sum()) == pytest.approx(2/3, abs=1e-5)
    fresh = box_certificate(result["X"], result["weights"], criterion, depth=result["depth"])
    assert result["efficiency_bound"] == pytest.approx(fresh["efficiency_bound"], rel=1e-12)
    assert result["efficiency_bound"] >= 1-1e-6


def test_caps_and_arguments():
    result = continuous_design(2, max_iter=0)
    assert result["reason"] in ("max_iter", "target")
    assert result["efficiency_bound"] == box_certificate(result["X"], result["weights"], depth=result["depth"])["efficiency_bound"]
    for args in (dict(k=7), dict(k=1, criterion="E"), dict(k=1, criterion="I"),
                 dict(k=1, X0=torch.zeros(3, 1)), dict(k=1, depth=7, max_depth=6)):
        with pytest.raises(ValueError):
            continuous_design(**args)
