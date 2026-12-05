import math

import pytest
import torch

from torchoed import box_certificate, polynomial_features
from torchoed.continuous import _bernstein_max


def oracles():
    X = torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64)
    grid = torch.cartesian_prod(*[X[:, 0]]*2)
    u = (105 + 5*math.sqrt(57))/192
    v = (405 + 65*math.sqrt(57))/1536
    w = torch.tensor([v/4 if bool((x != 0).all()) else
                      (u-v)/2 if bool((x != 0).any()) else 1-2*u+v for x in grid],
                     dtype=torch.float64)
    return [(X, X.new_full((3,), 1/3), "D", 3., 1.),
            (X, X.new_tensor([.25, .5, .25]), "A", 8., 1.),
            (X, X.new_tensor([.25, .5, .25]), "D", 4., .75),
            (grid, w, "D", 6., 1.)]


@pytest.mark.parametrize("case", range(4))
def test_exact_oracles(case):
    X, w, criterion, upper, bound = oracles()[case]
    for depth in (1, 2, 3):
        result = box_certificate(X, w, criterion, depth=depth)
        assert result["upper"] == pytest.approx(upper, rel=1e-12)
        assert result["efficiency_bound"] == pytest.approx(bound, rel=1e-12)
    if case == 0:
        assert box_certificate(X, w, depth=0)["upper"] == pytest.approx(9., rel=1e-12)
    if case in (0, 1):
        F = polynomial_features(X, 2)
        M = F.mT @ (w[:, None]*F)
        value = torch.linalg.slogdet(M).logabsdet if case == 0 else -torch.linalg.inv(M).trace()
        assert result["value"] == pytest.approx(float(value), rel=1e-12)
        if case == 1:
            assert result["value"] == pytest.approx(-8., rel=1e-12)


@pytest.mark.parametrize("k", (1, 2))
@pytest.mark.parametrize("seed", range(3))
def test_dense_grid_enclosure(k, seed):
    gen = torch.Generator().manual_seed(seed)
    X = 2*torch.rand(9, k, dtype=torch.float64, generator=gen)-1
    w = -torch.rand(9, dtype=torch.float64, generator=gen).log()
    w /= w.sum()  # Normalized independent Exp(1) draws are Dirichlet(1).
    F = polynomial_features(X, 2)
    H = torch.linalg.inv(F.mT @ (w[:, None]*F))
    points = torch.linspace(-1, 1, 10001 if k == 1 else 201, dtype=torch.float64)
    grid = points[:, None] if k == 1 else torch.cartesian_prod(points, points)
    G = polynomial_features(grid, 2)
    for criterion, Q in (("D", H), ("A", H@H)):
        grid_max = float((G*(G@Q)).sum(1).max())
        values = [box_certificate(X, w, criterion, depth=d)["upper"] for d in range(4)]
        assert all(v >= grid_max*(1-1e-12) for v in values)
        assert all(b <= a*(1+1e-12) for a, b in zip(values, values[1:]))


def test_moment_and_argument_boundaries():
    X, w, _, _, _ = oracles()[0]
    A = box_certificate(X, w, "A")
    I = box_certificate(X, w, "I", B=torch.eye(3, dtype=X.dtype))
    assert I == A
    for kwargs in (dict(max_elements=39), dict(depth=-1), dict(criterion="I"),
                   dict(criterion="I", B=-torch.eye(3, dtype=X.dtype)),
                   dict(criterion="A", B=torch.eye(3, dtype=X.dtype))):
        with pytest.raises(ValueError):
            box_certificate(X, w, **kwargs)
    with pytest.raises(ValueError):
        box_certificate(X, w*2)
    with pytest.raises(ValueError):
        box_certificate(X+2, w)
    with pytest.raises(ValueError):
        box_certificate(X.float(), w)
    with pytest.raises(ValueError):
        box_certificate(X*0, w)


@pytest.mark.parametrize("case", range(4))
def test_forced_tiling_oracles(case):
    X, w, criterion, upper, bound = oracles()[case]
    r = box_certificate(X, w, criterion, depth=3, max_elements=40)
    assert r["upper"] == pytest.approx(upper, rel=1e-12)
    assert r["efficiency_bound"] == pytest.approx(bound, rel=1e-12)


def test_tiled_max_and_flat_index():
    gen = torch.Generator().manual_seed(0)
    X = 2*torch.rand(12, 3, dtype=torch.float64, generator=gen)-1
    w = -torch.rand(12, dtype=X.dtype, generator=gen).log(); w /= w.sum()
    F = polynomial_features(X, 2); H = torch.linalg.inv(F.mT@(w[:, None]*F))
    tiled = _bernstein_max(H, 3, 3, X, 40)
    untiled = _bernstein_max(H, 3, 3, X, 40**3)
    assert tiled[0] == pytest.approx(untiled[0], rel=1e-12)
    assert tiled[1] == untiled[1]
